"""
Functionality for plotting
"""
import matplotlib.pyplot as plt
import numpy as np
from postprocessing.helpers import RAD2MAS, normalize_residuals, epochs_to_years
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
) -> None:
    """Plot rsw differences, centered on 1"""
    assert np.array_equal(state_history1[:,0], state_history2[:,0])
    epochs = state_history1[:,0]

    rotation_matrices = [inertial_to_rsw_rotation_matrix(state) for state in state_history1[:,1:]]

    points_to_plot = []
    for i in range(len(epochs)):

        mat = rotation_matrices[i]
        position_diff = state_history2[i,1:4] - state_history1[i,1:4]
        rsw_diff = mat @ position_diff
        # Append one row
        points_to_plot.append(
            {
                'epochs': epochs[i],
                'r': rsw_diff[0],
                's': rsw_diff[1],
                'w': rsw_diff[2],
            }
        )

    points_to_plot = pd.DataFrame(points_to_plot)
    points_to_plot['epochs'] = epochs_to_years(points_to_plot['epochs'])

    fig, ax = plt.subplots(3, 1, constrained_layout=True, sharex=True)
    components = ('r', 's', 'w')
    for ax_, comp in zip(ax, components):
        sns.lineplot(
            points_to_plot,
            x='epochs',
            y=comp,
            ax=ax_,
        )

    ax[-1].set(xlabel='Epoch (yr)')
    ax[0].set_ylabel(r'Radial $R$ (m)')
    ax[1].set_ylabel(r'Along-track $S$ (m)')
    ax[2].set_ylabel(r'Cross-track $W$ (m)')

    return ax


