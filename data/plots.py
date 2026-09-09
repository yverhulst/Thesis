from matplotlib import pyplot as plt
from analysis.utils import gaia_table
from pathlib import Path
import seaborn as sns
import numpy as np
from tudatpy.constants import ASTRONOMICAL_UNIT

GAIA_ASTEROID_ARCHIVE = Path(__file__).parent / 'SsoSource'/'gaia_source_archive.parquet'
FIG_SAVE_DIR = Path().cwd() / 'output' / 'figures' / 'data_plots'
FIG_SAVE_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(context='paper', style='darkgrid')

def plot_gaia_orbit_scatter():
    """Plot Gaia asteroid orbits by semi major axis relative uncertainty"""
    table = gaia_table().copy()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, constrained_layout=True, figsize=(5, 2.5),
        sharey=True, width_ratios=(5, 1),
    )
    table = table.assign(
        semi_major_axis = lambda df: np.vstack(df['orbit_elements'])[:,0] / ASTRONOMICAL_UNIT
    )
    # Scatter orbits
    sns.scatterplot(
        table,
        x='semi_major_axis',
        y='constr',
        hue='major_class',
        ax=ax1,
        rasterized=True,
        s=5,
    )
    ax1.set(
        yscale='log', xlabel=r'$a$ (au)', ylabel=r'$\sigma_a / a$', xlim=(0, 8)
    )
    sns.move_legend(ax1, loc='upper right', title='', fontsize='x-small')
    # Show density with KDE
    sns.kdeplot(
        y=table['constr'],
        ax=ax2,
    )
    ax2.set(xlabel='Density')

    fig.savefig(FIG_SAVE_DIR / 'gaia_orbit_scatter.pdf', dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    plot_gaia_orbit_scatter()
    plt.show()
