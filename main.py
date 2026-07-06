from simulations.config import EstimationConfig
from simulations.estimation import Estimation
import numpy as np
from postprocessing.plotters import plot_residuals_over_time, plot_residual_scatter, plot_position_diff
import matplotlib.pyplot as plt
import pandas as pd
import time
from simulations.config import ABM


start = time.time()
integrator = ABM(
    initial_step=12*3600,
    min_step = 12*3600,
    max_step = 3*86400,
    rtol=1e-10,
    atol=1e-10,
)
config = EstimationConfig(integrator=integrator, small_body_perturbations=1)
est = Estimation(config, 779)
results = est.run_estimation()
end = time.time()
print('Time',end - start)
plot_residuals_over_time(results.residuals_al_ac, results.outlier_rejection_flags)
plt.show()
print(results.metadata)

