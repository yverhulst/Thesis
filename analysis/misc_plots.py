import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from postprocessing.plotters import enable_minor_grid
from analysis.utils import gaia_table, MAJOR_ORBIT_GROUPS
from tudatpy.constants import ASTRONOMICAL_UNIT
from pathlib import Path

sns.set_theme(context='paper', style='darkgrid')
FIG_SAVE_DIR = Path.cwd() / 'output' / 'figures' / 'misc'
FIG_SAVE_DIR.mkdir(parents=True, exist_ok=True)

def plot_gaia_table_contents():
    """Plot orbits in Gaia table"""
    table = gaia_table()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, constrained_layout=True, figsize=(5.5, 3.3),
        sharey=True, width_ratios=(5, 1),
    )
    table = table.assign(
        semi_major_axis=lambda df: np.vstack(df['orbit_elements'])[:, 0] / ASTRONOMICAL_UNIT
    )
    order = [x for k, v in MAJOR_ORBIT_GROUPS.items() for x in v]
    # Scatter orbits
    sns.scatterplot(
        table,
        x='semi_major_axis',
        y='constr',
        hue='class',
        hue_order=order,
        ax=ax1,
        rasterized=True,
        s=3,
    )
    ax1.set(
        yscale='log', xlabel=r'$a$ (au)', ylabel=r'$\sigma_a / a$', xscale='log',
    )
    enable_minor_grid(ax1)
    sns.move_legend(ax1, loc='lower center',bbox_to_anchor=(.5,1), title='', fontsize='x-small',
                    markerscale=2, ncol=6)
    # Show density with KDE
    sns.kdeplot(
        y=table['constr'],
        ax=ax2,
        color='black'
    )
    ax2.set(xlabel='Density')
    enable_minor_grid(ax2, which_axis='y')

    fig.savefig(FIG_SAVE_DIR / 'gaia_orbit_scatter.pdf', dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    plot_gaia_table_contents()
    plt.show()