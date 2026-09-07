from matplotlib import pyplot as plt
from data.gaia import gaia_object_catalog
from pathlib import Path
import numpy as np
from scipy.stats import gaussian_kde
from postprocessing.plotters import format_plots
from tudatpy.constants import ASTRONOMICAL_UNIT as au
from tudatpy.astro.element_conversion import cartesian_to_keplerian, j2000_to_eclipj2000

GAIA_ASTEROID_ARCHIVE = Path(__file__).parent / 'SsoSource'/'gaia_source_archive.parquet'
format_plots()

def plot_gaia_orbits_by_uncertainty(fig_save_dir: Path):
    """Plot Gaia asteroid orbits by semi major axis relative uncertainty"""
    asteroid_table = gaia_object_catalog(GAIA_ASTEROID_ARCHIVE)
    asteroid_table = asteroid_table.assign(
        a=lambda x: x['h_state_vector'].apply(
            lambda state: cartesian_to_keplerian(
                np.concatenate((j2000_to_eclipj2000() @ state[:3],
                                j2000_to_eclipj2000() @ state[3:])),
                gravitational_parameter=1.32712440042e20,
            )[0]
        ))
    asteroid_table = asteroid_table.assign(
        sigma_a=lambda x: np.sqrt(
            np.vstack(x['orbital_elements_var_covar_matrix'])[::6, 0])).dropna()
    asteroid_table = asteroid_table.assign(
        orbit_accuracy=lambda x: x.sigma_a / x.a
    )

    fig, (ax, ax_density) = plt.subplots(
        1, 2, sharey=True, gridspec_kw={'width_ratios': [4, 1], 'wspace': 0.05})
    ax.scatter(
        asteroid_table['a']/au,
        asteroid_table['orbit_accuracy'],
        alpha=0.2,
        s=5,
        rasterized=True,
    )

    ax.set_yscale('log')
    ax.set_xscale('log')
    ax.set_xlabel(r'$a$ (AU)')
    ax.set_ylabel(r'$\sigma_a/a$')

    log_acc = np.log10(asteroid_table['orbit_accuracy'])
    kde = gaussian_kde(log_acc)
    y_grid = np.logspace(log_acc.min(), log_acc.max(), 200)
    density = kde(np.log10(y_grid))
   # ax_density.fill_betweenx(y_grid, density, alpha=0.4)
    ax_density.plot(density, y_grid)
    ax_density.set_xlabel('Density')

    fig.savefig(fig_save_dir/'orbit_uncertainty.pdf')


if __name__ == '__main__':
    fig_save_dir = Path.cwd() / 'output' / 'figures' / 'gaia_data'
    fig_save_dir.mkdir(parents=True, exist_ok=True)
    plot_gaia_orbits_by_uncertainty(fig_save_dir)
    plt.show()
