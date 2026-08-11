from simulations import VariableRKF
from simulations.config import EstimationConfig
from simulations.estimation import Estimation
from tudatpy.dynamics.propagation_setup.integrator import CoefficientSets
import numpy as np
from postprocessing.plotters import plot_residuals_over_time, plot_residual_scatter, plot_position_diff
import matplotlib.pyplot as plt
import pandas as pd
import time
from simulations.config import ABM
from simulations.asteroid_data import AsteroidData

start = time.time()
config = EstimationConfig()
est = Estimation(config, 3557)
results = est.run_estimation()
end = time.time()
print('Time',end - start)
plot_residuals_over_time(results.residuals_al_ac, results.outlier_rejection_flags)
plt.show()
print(results.metadata)

