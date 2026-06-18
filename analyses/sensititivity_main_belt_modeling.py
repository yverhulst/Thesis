"""Find sensitivity of asteroid orbits to modeling of main belt perturbers"""
from Code.simulations.estimation_pipeline import EstimationPipeline
from Code.simulations.config import EstimationConfig

OUTPUT_DIR = 'output/main_belt_modeling/'

# Generate solutions

config_full_373_pert = EstimationConfig(
    small_body_perturbations=2,
    output_directory=OUTPUT_DIR,
)

estimation = EstimationPipeline(config_full_373_pert, 779)
estimation.run_estimation()
