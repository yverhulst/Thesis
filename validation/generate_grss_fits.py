"""Use the GRSS environment to generate fits for some sample"""
import pickle
import time
from grss import fit
import numpy as np
import multiprocessing as mp
np.set_printoptions(precision=40, linewidth=np.inf)

_output_path = None

def do_fit(mpc_number) -> None:
    # Basic from '(12104) Chesley orbit determination test' tutorial
    while True:
        try:
            body_id = str(mpc_number)
            init_sol, init_cov, nongrav_info = fit.get_sbdb_info(body_id)
            de_kernel = 440


            optical_obs_file = None
            t_min_tdb = None
            t_max_tdb = None
            debias_lowres = True
            deweight = True
            eliminate = False
            num_obs_per_night = 5
            verbose = False
            obs_df = fit.get_optical_obs(body_id, optical_obs_file, t_min_tdb, t_max_tdb, debias_lowres, deweight, eliminate, num_obs_per_night, verbose)
            obs_df = fit.add_radar_obs(obs_df, t_min_tdb, t_max_tdb, verbose)
            gaia_dr = 'gaiafpr'
            obs_df = fit.add_gaia_obs(obs_df, t_min_tdb, t_max_tdb, gaia_dr, verbose, gaia_file='data/SsoObservation/gaia_astrometry_archive.parquet')

            n_iter_max = 20
            fit_sim = fit.FitSimulation(init_sol, obs_df, init_cov, n_iter_max=n_iter_max, de_kernel=de_kernel, nongrav_info=nongrav_info)
            fit_sim.filter_lsq(verbose=False)

            # Save results
            fitted_params = np.array(list(fit_sim.x_nom.values()))
            covariance = fit_sim.covariance

            np.savez(f'{_output_path}/{body_id}.npz', state=fitted_params, covariance=covariance, epoch=init_sol['t'])
            break

        except Exception as err:
            print(err)
            time.sleep(2) # prevent many queries after eachother


def _setup_worker(output_path: str):
    global _output_path
    _output_path = output_path


if __name__ == "__main__":

    sample = [np.int64(67859), np.int64(29946), np.int64(51056), np.int64(5309), np.int64(29565)]

    context = mp.get_context('spawn')
    with context.Pool(
        processes=4,
        initializer=_setup_worker,
        initargs=('output/grss/vv',)
    ) as pool:
        for i, _ in enumerate(pool.imap_unordered(do_fit, sample)):
            print(f'{i}/{len(sample)}')

