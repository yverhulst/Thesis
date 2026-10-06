from simulations import Estimation, EstimationConfig, EstimationInputs
from postprocessing.plotters import plot_residuals_over_time_from_results
import matplotlib.pyplot as plt

estimation = Estimation(
    EstimationConfig(),
    EstimationInputs.load_defaults(779)
)

results = estimation.run_estimation()

plot_residuals_over_time_from_results(results, al_only=True)
plt.title('own code')
plt.grid()
plt.show()