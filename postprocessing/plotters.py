"""
Functionality for plotting
"""
import matplotlib.pyplot as plt
import numpy as np
from postprocessing.helpers import RAD2MAS, normalize_residuals, epochs_to_years, covariance_cart_to_rtn, \
    interpolate_state_history_arrays
from tudatpy.astro.frame_conversion import inertial_to_rsw_rotation_matrix
from simulations import EstimationResults
import seaborn as sns
import pandas as pd


def plot_residuals_over_time_from_results(
        results: EstimationResults,
        normalize: bool = False,
        al_only: bool = False,
) -> None:
    """Quickly plot residuals from an EstimationResult"""
    residuals = results.residuals_al_ac
    if normalize:
        residuals = normalize_residuals(residuals, results.astrometry_table)
    outlier_flags = results.outlier_rejection_flags

    residuals_to_plot = pd.DataFrame(
        {
            'epochs': epochs_to_years(residuals[:,0]),
            'residuals_first': residuals[:,1] * RAD2MAS if not normalize else residuals[:,1],
            'residuals_second': residuals[:,2] * RAD2MAS if not normalize else residuals[:,2],
            'outlier_flags': np.where(outlier_flags, 'Accepted', 'Rejected'),
        }
    )

    if al_only:
        fig, ax = plt.subplots(constrained_layout=True,squeeze=False)
    else:
        fig, ax = plt.subplots(2,1,constrained_layout=True,squeeze=False, sharex=True, figsize=(5, 4))

    sns.scatterplot(
        residuals_to_plot,
        ax=ax[0,0],
        x='epochs',
        y='residuals_first',
        hue='outlier_flags',
        style='outlier_flags',
        markers={'Accepted': 'o', 'Rejected': 'X'},
    )
    ax[0,0].set(ylabel=r'$\Delta AL$ (mas)', xlabel='Epoch (yr)')

    if not al_only:
        sns.scatterplot(
            residuals_to_plot,
            ax=ax[1,0],
            x='epochs',
            y='residuals_second',
            legend=False,
            hue='outlier_flags',
            style='outlier_flags',
            markers={'Accepted': 'o', 'Rejected': 'X'},
        )
        ax[1,0].set(xlabel='Epoch (yr)', ylabel=r'$\Delta AC$ (mas)')

    sns.move_legend(ax[0,0], loc='lower right', fontsize='x-small', frameon=True, title='')


def enable_minor_grid(axes, which_axis='both'):
    """Enable minor grid on plots"""
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    for ax in axes.flatten():
        if which_axis == 'x' or which_axis == 'both':
            ax.xaxis.minorticks_on()
        if which_axis == 'y' or which_axis == 'both':
            ax.yaxis.minorticks_on()
        ax.grid(True, which='minor', axis=which_axis, linestyle='--', linewidth=.4)



def plot_rsw_differences(
    state_history1: np.ndarray,
    state_history2: np.ndarray,
    label: str | None = None,
    color : str = "tab:blue",
    state_covariance: np.ndarray | None = None,
    ax: plt.Axes = None,
    absolute: bool = False,
) -> plt.Axes:
    """Plot rsw differences
    Parameters
    ----------
    state_history1 : np.ndarray
        State history array of orbit 1 (diff is centered on this orbit, and at this orbits time steps)
    state_history2 : np.ndarray
        State history array of orbit 2
    label : str
        Label to give to difference
    color : str
        Color of line
    state_covariance : np.ndarray
        If present, plots RTN covariance as 1 and 3 sigma band. Assumed to belong to state_history1
    ax: plt.Axes
        Plot on these 3x1 axes or create a new one
    absolute : bool
        If true, plots the absolute difference on a log y-scale, with the 1 and 3 sigma levels as lines instead of bands
    """
    if state_covariance is not None:
        assert len(state_covariance) == 6 * len(state_history1)

    point_boundary = 4
    # Interpolate
    state_history1 = state_history1[point_boundary:-point_boundary]# Remove boundaries for interpolation
    epochs, states1 = state_history1[:,0], state_history1[:,1:]
    state_history2 = interpolate_state_history_arrays(state_history2, epochs, order=6)
    states2 = state_history2[:,1:]

    # Compute differences and store in DF
    points_to_plot = []
    for i, (e, s1, s2) in enumerate(zip(epochs, states1, states2)):

        rotation_matrix = inertial_to_rsw_rotation_matrix(s1)
        position_diff = s1[:3] - s2[:3]
        rsw_diff = rotation_matrix @ position_diff
        entry = {
                'epochs': epochs[i],
                'r': rsw_diff[0],
                's': rsw_diff[1],
                'w': rsw_diff[2],
            }

        if state_covariance is not None:
            rtn_covariance = covariance_cart_to_rtn(
                state_covariance[(i+point_boundary)*6:(i+point_boundary+1)*6], s1)
            entry['r_s'], entry['s_s'], entry["w_s"] = np.sqrt(np.diag(rtn_covariance)[:3])
        # Append one row
        points_to_plot.append(entry)

    points_to_plot = pd.DataFrame(points_to_plot)
    points_to_plot['epochs'] = epochs_to_years(points_to_plot['epochs'])

    if ax is None:
        fig, ax = plt.subplots(3, 1, constrained_layout=True, sharex=True)
    components = ('r', 's', 'w')

    if absolute:
        points_to_plot[list(components)] = points_to_plot[list(components)].abs()

    for i, (ax_, comp) in enumerate(zip(ax, components)):
        sns.lineplot(
            points_to_plot,
            x='epochs',
            y=comp,
            ax=ax_,
            color=color,
            label=label if i == 0 else None,
        )
        if state_covariance is not None:
            cov = points_to_plot[f"{comp}_s"]
            for j in (1, 3):
                if absolute:
                    ax_.plot(
                        points_to_plot["epochs"],
                        j * cov,
                        color=color,
                        label=rf"{j}$\sigma$",
                        linestyle="--" if j == 1 else ":",
                    )
                else:
                    ax_.fill_between(
                        points_to_plot["epochs"],
                        j * cov,
                        j * -cov,
                        color=color,
                        label=rf"{j}$\sigma$",
                        alpha=.2,
                        hatch = "//////" if j == 1 else None
                    )
        if absolute:
            ax_.set_yscale('log')

    ax[0].legend(loc="upper right", fontsize="x-small", bbox_to_anchor=(1.1, 1.1))
    ax[-1].set(xlabel='Epoch (yr)')
    for ax_, name, symbol in zip(ax, ('Radial', 'Along-track', 'Cross-track'), ('R', 'S', 'W')):
        diff = rf'|\Delta {symbol}|' if absolute else rf'\Delta {symbol}'
        ax_.set_ylabel(rf'{name} ${diff}$ (m)')

    return ax


