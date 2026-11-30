from simulations import Estimation, EstimationConfig, EstimationInputs, DynamicsConfig, SmallBodyPerturbations, \
    LightDeflection, PhotocenterModel
from postprocessing.plotters import plot_residuals_over_time_from_results
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(context='paper', style='darkgrid')
estimation = Estimation(
    EstimationConfig(maximum_iterations=1),
    EstimationInputs.load_defaults(779)
)

results = estimation.run_estimation()

plot_residuals_over_time_from_results(results)
plt.suptitle('Asteroid 779')
#plt.savefig('residuals_779.pdf')
plt.show()