"""
Functionality for plotting
"""
import matplotlib.pyplot as plt
import numpy as np
from postprocessing.helpers import RAD2MAS
from tudatpy.astro.frame_conversion import inertial_to_rsw_rotation_matrix
import matplotlib as mpl

# SERIES = ['#0072B2', '#D55E00', '#009E73', '#CC79A7',
#           '#56B4E9', '#E69F00', '#000000', '#F0E442']
SERIES = mpl.color_sequences['okabe_ito']
RTN_COLORS = SERIES[:3]

# Colors for accepted/rejected observations
ACCEPTED = '#0072B2'
REJECTED = '#D55E00'

_INK = '#0b0b0b'
_SPINE = '#4a4945'
_GRID = '#d8d7cf'


def prettify_plots(context: str = 'paper'):
    """
    Set a clean, consistent style for every plot made afterward. Call once at the top of a file.

    Args:
        context (str): 'paper' for document-sized figures, 'talk' for larger text on slides
    """
    if context not in {'paper', 'talk'}:
        raise ValueError("context must be either 'paper' or 'talk'")

    scale = 1.25 if context == 'talk' else 1.0
    base = 10 * scale

    plt.rcParams.update({
        # Layout and output
        'figure.constrained_layout.use': True,
        'figure.figsize': (8.0, 4.5) if context == 'talk' else (6.3, 3.9),
        'figure.dpi': 130,
        'figure.facecolor': 'white',
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.08,
        'savefig.facecolor': 'white',
        'savefig.transparent': False,
        'savefig.format': 'pdf',
        'pdf.fonttype': 42,  # embed TrueType, so text stays selectable and searchable
        'ps.fonttype': 42,

        # Typography
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'],
        'mathtext.fontset': 'dejavusans',
        'font.size': base,
        'axes.titlesize': base + 1,
        'axes.titleweight': 'bold',
        'axes.titlelocation': 'left',
        'axes.titlepad': 6,
        'axes.labelsize': base,
        'axes.labelcolor': _INK,
        'xtick.labelsize': base - 1,
        'ytick.labelsize': base - 1,
        'legend.fontsize': base - 1,
        'legend.title_fontsize': base - 1,
        'figure.titlesize': base + 2,
        'figure.labelsize': base,

        # Axes 
        'axes.facecolor': 'white',
        'axes.edgecolor': _SPINE,
        'axes.linewidth': 1.0,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.axisbelow': True,
        'axes.grid': True,
        'axes.grid.axis': 'both',
        'grid.color': _GRID,
        'grid.linewidth': 0.8,
        'grid.alpha': 1.0,
        'xtick.color': _SPINE,
        'ytick.color': _SPINE,
        'xtick.labelcolor': _SPINE,
        'ytick.labelcolor': _SPINE,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'text.color': _INK,

        # Keep large tick values compact and render exponents as proper powers of ten.
        'axes.formatter.useoffset': True,
        'axes.formatter.use_mathtext': True,
        'axes.formatter.limits': (-3, 4),

        # Legend
        'legend.frameon': True,
        'legend.fancybox': False,
        'legend.facecolor': 'white',
        'legend.edgecolor': _GRID,
        'legend.framealpha': 1.0,
        'legend.borderpad': 0.5,
        'legend.handlelength': 1.6,
        'legend.handletextpad': 0.5,
        'legend.columnspacing': 1.2,
        'legend.labelspacing': 0.35,

        # Marks
        'axes.prop_cycle': plt.cycler(color=SERIES),
        'lines.linewidth': 1.8 * scale,
        'lines.markersize': 5 * scale,
        'lines.markeredgewidth': 1.0,
        'lines.solid_capstyle': 'round',
        'scatter.edgecolors': 'face',
        'patch.linewidth': 0.8,
        'hatch.linewidth': 0.8,
        'errorbar.capsize': 2,
        'image.cmap': 'Blues',
    })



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
        color = ACCEPTED,
        label = 'Accepted',
        facecolors='none'
    )
    axs[1].scatter(
        epoch_in_yrs(residuals_accepted[:, 0]),
        residuals_accepted[:, 2] * RAD2MAS,
        marker = 'o',
        color = ACCEPTED,
        label='Accepted',
        facecolors='none'
    )
    if len(residuals_rejected) > 0:
        axs[0].scatter(
            epoch_in_yrs(residuals_rejected[:, 0]),
            residuals_rejected[:, 1] * RAD2MAS,
            marker = 'x',
            color = REJECTED,
            label = 'Rejected'
        )
        axs[1].scatter(
            epoch_in_yrs(residuals_rejected[:, 0]),
            residuals_rejected[:, 2] * RAD2MAS,
            marker = 'x',
            color = REJECTED,
            label = 'Rejected'
        )

    for ax in axs:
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
        color = ACCEPTED,
        label = 'Accepted',
        facecolors='none'
    )
    if len(residuals_rejected) > 0:
        axs.scatter(
            residuals_rejected[:,1] ,
            residuals_rejected[:,2],
            marker = 'x',
            color = REJECTED,
            label = 'Rejected',
        )
    axs.set_xlabel('Residual AL (mas)' if al_ac else 'Residual RA (mas)')
    axs.set_ylabel('Residual AC (mas)' if al_ac else 'Residual DEC (mas)')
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

    ax.hist(residuals, bins=bins, range=residual_range, color=SERIES[0])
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
    ax.grid(True,axis='both', alpha=0.3)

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
        ax.plot(epoch_in_yrs(epochs), diff_x, color=RTN_COLORS[0], label='R' if rtn else 'x')
        ax.plot(epoch_in_yrs(epochs), diff_y, color=RTN_COLORS[1], label='S' if rtn else 'y')
        ax.plot(epoch_in_yrs(epochs), diff_z, color=RTN_COLORS[2], label='W' if rtn else 'z')

        if uncertainty is not None:
            rows_to_select = (uncertainty[:,0] > min(epochs)) & (uncertainty[:,0] < max(epochs))
            epochs, sig_x, sig_y, sig_z = uncertainty[rows_to_select].T
            ax.fill_between(epoch_in_yrs(epochs), -sigma_level*sig_x, sigma_level*sig_x,
                            color=RTN_COLORS[0], alpha=0.3,
                            label=rf'{sigma_level}*$\sigma_x$')
            ax.fill_between(epoch_in_yrs(epochs), -sigma_level*sig_y, sigma_level*sig_y,
                            color=RTN_COLORS[1], alpha=0.3,
                            label=rf'{sigma_level}*$\sigma_y$')
            ax.fill_between(epoch_in_yrs(epochs), -sigma_level*sig_z, sigma_level*sig_z,
                            color=RTN_COLORS[2], alpha=0.3,
                            label=rf'{sigma_level}*$\sigma_z$')

        ax.set_ylabel('Position difference (m)')

    ax.set_xlabel('Epoch (yr)')
    ax.legend()
    ax.set_title(title)
    return ax
