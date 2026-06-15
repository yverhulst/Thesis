from grss import fit
import numpy as np
np.set_printoptions(precision=40, linewidth=np.inf)

# We follow the setup from '(12104) Chesley orbit determination test' tutorial
body_id = '12104'
init_sol, init_cov, nongrav_info = fit.get_sbdb_info(body_id)
de_kernel = 440

add_gaia_obs = True
optical_obs_file = None
t_min_tdb = None
t_max_tdb = None
debias_lowres = True
deweight = True
eliminate = False
num_obs_per_night = 4
verbose = True
obs_df = fit.get_optical_obs(body_id, optical_obs_file, t_min_tdb, t_max_tdb, debias_lowres, deweight, eliminate, num_obs_per_night, verbose)
obs_df = fit.add_radar_obs(obs_df, t_min_tdb, t_max_tdb, verbose)
if add_gaia_obs:
    gaia_dr = 'gaiafpr'
    obs_df = fit.add_gaia_obs(obs_df, t_min_tdb, t_max_tdb, gaia_dr, verbose)

n_iter_max = 10
fit_sim = fit.FitSimulation(init_sol, obs_df, init_cov, n_iter_max=n_iter_max, de_kernel=de_kernel, nongrav_info=nongrav_info)

fit_sim.filter_lsq()

fit_sim.print_summary()

# Save results
fitted_params = np.array(list(fit_sim.x_nom.values()))
covariance = fit_sim.covariance

np.save(f'validation/grss_output/state_{body_id}.npy', fitted_params)
np.save(f'validation/grss_output/cov_{body_id}.npy', covariance)