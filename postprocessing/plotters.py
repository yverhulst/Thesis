"""
Functionality for plotting
"""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from postprocessing.helpers import RAD2MAS, normalize_residuals
from tudatpy.astro.frame_conversion import inertial_to_rsw_rotation_matrix
from simulations import EstimationResults


def _show_stats(ax: matplotlib.axes.Axes,
               mean: float,
               std: float,
               units: str = '',):
    """Show mean/standard deviation"""
    stats = f'Mean: {mean:.3f} {units}\nStd: {std:.3f} {units}'
    ax.text(
        0.97,
        0.97,
        stats,
        transform=ax.transAxes,
        ha='right',
        va='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
        fontsize='x-small'
    )


def scatter_residuals_over_time(epochs: np.ndarray,
                             residuals_to_plot: np.ndarray,
                             normalized: bool = False,
                             show_stats: bool = False,
                             ax = None,
                             *plot_args,
                             **plot_kwargs):
    """Plot residuals over time with epochs in years and residuals in mas

    Parameters
    ----------
    normalized : bool
        If the residuals are normalized or not
    epochs : np.ndarray
        Array of epochs in s since j2000
    residuals_to_plot : np.ndarray
        Residuals to plot in radians
    ax : matplotlib.axes.Axes
        Axes to plot on
        """
    if len(epochs) != len(residuals_to_plot):
        raise ValueError('Lengths of epochs and residuals_to_plot do not match')

    if ax is None:
        fig, ax = plt.subplots(constrained_layout=True)

    epoch_in_years = lambda epoch: epoch / (365.25*86400) + 2000

    ax.scatter(
        epoch_in_years(epochs), # Convert to year
        residuals_to_plot if normalized else residuals_to_plot * RAD2MAS,
        *plot_args,
        **plot_kwargs
    )

    if show_stats:
        mean, std = np.mean(residuals_to_plot), np.std(residuals_to_plot)
        units = ''
        if not normalized:
            mean *= RAD2MAS
            std *= RAD2MAS
            units = 'mas'
        _show_stats(ax, mean, std, units)

    return ax


def scatter_residuals_over_time_from_result(results_object: EstimationResults,
                                            normalize: bool = False,
                                            al_ac = True,):
    """
    From an estimation result object, plot the residual scatter over time
    """
    if not al_ac and normalize:
        raise NotImplementedError('Normalization on RA/DEC residuals not possible')

    if al_ac:
        residuals_array = results_object.residuals_al_ac
    else:
        residuals_array = results_object.residuals_ra_dec

    if normalize:
        residuals_array = normalize_residuals(residuals_array, results_object.astrometry_table)

    # Select accepted and rejected observations
    outlier_rejection_flags = results_object.outlier_rejection_flags
    residuals_accepted = residuals_array[outlier_rejection_flags]
    residuals_rejected = residuals_array[~outlier_rejection_flags]

    fig, ax = plt.subplots(1, 2, constrained_layout=True)

    scatter_residuals_over_time(
        residuals_accepted[:,0],
        residuals_accepted[:,1],
        normalized=normalize,
        marker = 'o',
        color = 'green',
        label = 'Accepted',
        facecolors='none',
        show_stats=True,
        ax=ax[0]
    )
    scatter_residuals_over_time(
        residuals_accepted[:,0],
        residuals_accepted[:,2],
        normalized=normalize,
        marker = 'o',
        color = 'green',
        label='Accepted',
        facecolors='none',
        show_stats=True,
        ax=ax[1]
    )
    if len(residuals_rejected) > 0:
        scatter_residuals_over_time(
            residuals_rejected[:,0],
            residuals_rejected[:, 1],
            normalized=normalize,
            marker = 'x',
            color = 'red',
            label = 'Rejected',
            ax=ax[0]
        )
        scatter_residuals_over_time(
            residuals_rejected[:,0],
            residuals_rejected[:, 2],
            normalized=normalize,
            marker = 'x',
            color = 'red',
            label = 'Rejected',
            ax=ax[1]
        )

    for i, ax_ in enumerate(ax):
        ax_.set_xlabel('Epoch (yr)')
        if not normalize:
            ax_.set_ylabel('Residual (mas)')
        else:
            ax_.set_ylabel('Normalized residual')
        ax_.legend()

    ax[0].set_title('Along-scan (AL)' if al_ac else 'Right ascension')
    ax[1].set_title('Across-scan (AC)' if al_ac else 'Declination')

    return ax

# def plot_residual_scatter(residuals_array,
#                           outlier_rejection_flags: np.ndarray,
#                           al_ac = True,
#                           axs = None):
#     """
#     Scatter residuals in AL/AC or RA/DEC
#
#     Args:
#         residuals_array (np.ndarray): Array of residuals as [time, r1, r2]
#         outlier_rejection_flags (np.ndarray): Flags of outlier rejection
#         al_ac (bool): If residual array is of type AL/AC (true) or RA/Dec (false)
#
#     """
#     if axs is None:
#         fig, axs = plt.subplots()
#
#     residuals_accepted = residuals_array[outlier_rejection_flags] * RAD2MAS
#     residuals_rejected = residuals_array[~outlier_rejection_flags] * RAD2MAS
#
#     axs.scatter(
#         residuals_accepted[:,1],
#         residuals_accepted[:,2],
#         marker = 'o',
#         color = 'green',
#         label = 'Accepted',
#         facecolors='none'
#     )
#     if len(residuals_rejected) > 0:
#         axs.scatter(
#             residuals_rejected[:,1] ,
#             residuals_rejected[:,2],
#             marker = 'x',
#             color = 'red',
#             label = 'Rejected',
#         )
#     axs.set_xlabel('Residual AL (mas)' if al_ac else 'Residual RA (mas)')
#     axs.set_ylabel('Residual AC (mas)' if al_ac else 'Residual DEC (mas)')
#     axs.legend()
#     #ax.set_aspect('equal')
#
#     return axs

def plot_residual_histogram(residuals_to_plot: np.ndarray,
                            normalized: bool = False,
                            show_stats: bool = False,
                            ax = None,
                            *hist_args,
                            **hist_kwargs):
    """
    Plot histogram of residuals.
    """
    if ax is None:
        fig, ax = plt.subplots(constrained_layout=True)

    ax.hist(residuals_to_plot if normalized else residuals_to_plot * RAD2MAS,
            *hist_args,
            **hist_kwargs)

    if show_stats:
        mean, std = np.mean(residuals_to_plot), np.std(residuals_to_plot)
        _show_stats(
            ax,
            mean if normalized else mean * RAD2MAS,
            std if normalized else std * RAD2MAS,
            units = '' if normalized else 'mas',
        )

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
        ax.plot(epoch_in_yrs(epochs), diff_x,  label='R' if rtn else 'x')
        ax.plot(epoch_in_yrs(epochs), diff_y,  label='S' if rtn else 'y')
        ax.plot(epoch_in_yrs(epochs), diff_z,  label='W' if rtn else 'z')

        if uncertainty is not None:
            rows_to_select = (uncertainty[:,0] > min(epochs)) & (uncertainty[:,0] < max(epochs))
            epochs, sig_x, sig_y, sig_z = uncertainty[rows_to_select].T
            ax.fill_between(epoch_in_yrs(epochs), -sigma_level*sig_x, sigma_level*sig_x, alpha=0.3,
                            label=rf'{sigma_level}*$\sigma_x$')
            ax.fill_between(epoch_in_yrs(epochs), -sigma_level*sig_y, sigma_level*sig_y, alpha=0.3,
                            label=rf'{sigma_level}*$\sigma_y$')
            ax.fill_between(epoch_in_yrs(epochs), -sigma_level*sig_z, sigma_level*sig_z,alpha=0.3,
                            label=rf'{sigma_level}*$\sigma_z$')

        ax.set_ylabel('Position difference (m)')

    ax.set_xlabel('Epoch (yr)')
    ax.legend()
    ax.set_title(title)
    return ax
