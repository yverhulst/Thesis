from jaraco.functools import passthrough
from tudatpy.estimation import estimation_analysis
import numpy as np
from tudatpy.estimation.observations.observations_processing import observation_filter, ObservationFilterType
from tudatpy.estimation.observations import create_filtered_observation_collection, create_new_observation_collection

class EstimatorWithOutlierRejection:
    """
    Object acting as the estimator, performing outlier rejecting internally according to Carpino (2003)
    """
    def __init__(self,
                 tudat_estimator: estimation_analysis.Estimator,
                 observation_collection,
                 chi2_rec: float = 7,
                 chi2_rej: float = 8,
                 iterations: int = 30,
                 starting_tolerance: float = 1e-8):
        """
        Object acting as the estimator, performing outlier rejecting internally according to Carpino (2003)

        Args:
            tudat_estimator (Estimator): Regular Tudat estimator object
            observation_collection: Observation collection input to the estimator
            chi2_rec (float): Chi^2 recovery threshold
            chi2_rej (float): Chi^2 rejection threshold
            iterations (int): Maximum number of iterations to perform
            starting_tolerance (float): Starting tolerance convergence checker
        """
        # Input validation
        if chi2_rec > chi2_rej:
            raise ValueError('Chi2 recovery must be lower than Chi2 rejection')
        if iterations < 1:
            raise ValueError('Number of iterations must be greater than 0')

        # Assign properties
        self.estimator = tudat_estimator
        self.observation_collection = observation_collection
        self.chi2_rec = chi2_rec
        self.chi2_rej = chi2_rej
        self.iterations = iterations
        self.tolerance = starting_tolerance

        # Recover weight/covariance matrix from observation collection
        weight_matrix = observation_collection.get_concatenated_weight_matrix().toarray()
        covariance_matrix = np.linalg.inv(weight_matrix)
        covariance_matrix = 0.5 * (covariance_matrix + covariance_matrix.T) # Force symmetry
        self.measurement_covariance = covariance_matrix

        # Set observation acceptance flags (all true initially)
        number_of_obs = len(self.observation_collection.get_concatenated_observation_times())
        self.accepted_observation_flags = np.full(number_of_obs, True)

        self.converged = False # Flag if estimation has converged

    @property
    def number_of_accepted_obs(self):
        """Return the number of accepted observations"""
        return np.count_nonzero(self.accepted_observation_flags)


    def _get_weight_matrix(self):
        """
        Re-calculate the weight matrix for the included observations. The rows/columns for rejected observations are
        zeroed out. This is mathematically equivalent to excluding the observations from the estimation entirely.

        Returns:
            np.ndarray: Adjusted weight matrix
        """
        accepted_obs_indices = np.argwhere(
            np.repeat(self.accepted_observation_flags, 2)  # Repeat necessary because covariance is of size 2Nx2N
        )
        accepted_obs_indices = accepted_obs_indices.ravel()

        # Create a submatrix for the covariance of only the accepted observations
        ix = np.ix_(accepted_obs_indices, accepted_obs_indices)  # Selects rows and columns with these indices
        measurement_covariance_accepted = self.measurement_covariance[ix]

        # Get weight matrix of the accepted measurements and cast back into original 2Nx2N shape
        weight_matrix_accepted = np.linalg.inv(measurement_covariance_accepted)
        weight_matrix_new = np.zeros_like(self.measurement_covariance)
        weight_matrix_new[ix] = weight_matrix_accepted

        # Force symmetry in weight matrix
        weight_matrix_new = 0.5 * (weight_matrix_new + weight_matrix_new.T)

        return weight_matrix_new

    def _get_chi2_values(self,
                         jacobian_matrix: np.ndarray,
                         parameter_covariance: np.ndarray,
                         pre_fit_residuals: np.ndarray,
                         parameter_delta: np.ndarray,) -> np.ndarray:
        """
        Calculate Chi^2 (normalized squared residual) values of each observation

        Args:
            jacobian_matrix (np.ndarray): Jacobian (design) matrix
            parameter_covariance (np.ndarray): Parameter covariance matrix (A^TWA)
            pre_fit_residuals (np.ndarray): Pre-fit residuals (wrt the reference orbit)
            parameter_delta (np.ndarray): Least-squares update to the estimated parameters

        Returns:
            np.ndarray: Chi^2 value for each observation in same fixed order as observations
        """
        # Calculate the post-fit residuals (residuals wrt. the least-squares orbit)
        post_fit_residuals = pre_fit_residuals - jacobian_matrix @ parameter_delta # linear approximation
        post_fit_residuals = post_fit_residuals.reshape(-1, 2)

        chi2_array = []  # Store Chi^2 values for all individual observations
        for i in range(len(post_fit_residuals)):

            # Obtain the measurement covariance matrix (gamma_i)
            measurement_indices = np.array([2 * i, 2 * i + 1])
            single_measurement_covariance = self.measurement_covariance[np.ix_(measurement_indices, measurement_indices)]

            # Calculate residual covariance (gamma_chi)
            partials = jacobian_matrix[measurement_indices, :]
            if self.accepted_observation_flags[i]:  # Measurement was accepted into the fit
                residual_covariance = single_measurement_covariance - partials @ parameter_covariance @ partials.T
            else:  # Measurement was not included in fit
                residual_covariance = single_measurement_covariance + partials @ parameter_covariance @ partials.T

            # Compute normalized residual value
            residual_vector = post_fit_residuals[i]
            chi2 = residual_vector @ np.linalg.inv(residual_covariance) @ residual_vector.T
            chi2_array.append(chi2)

        chi2_array = np.array(chi2_array)
        assert np.all(chi2_array >= 0)

        return chi2_array

    def _update_flags(self,
                      chi2_array: np.ndarray,):
        """
        Compare computed chi^2 values against threshold to reject/recover observations and update accepted observations
        flags in-place.

        Args:
            chi2_array (np.ndarray): Array of computed chi^2 values
        """
        # Compute threshold values
        chi2_max = max(chi2_array[self.accepted_observation_flags])
        number_of_accepted_obs = self.accepted_observation_flags.sum()
        total_number_of_obs = len(self.accepted_observation_flags)
        fudge_term = 400 * 1.2 ** (- number_of_accepted_obs)
        thres1 = 0.25 * chi2_max + fudge_term
        thres2 = self.chi2_rej + fudge_term

        # Get update flags
        reject_observation_flags = self.accepted_observation_flags & (chi2_array > max(thres1, thres2))
        recover_observation_flags = ~self.accepted_observation_flags & (chi2_array < self.chi2_rec)

        # Limit number of rejections if larger than 20% of total number of available observations
        max_number_of_rejections = int(0.2 * total_number_of_obs)
        number_of_rejected_obs = reject_observation_flags.sum()
        if number_of_rejected_obs > max_number_of_rejections:
            # Get new observation indices to reject
            rejected_obs_chi2 = np.where(reject_observation_flags, chi2_array, -np.inf)
            chi2_indices_sorted = np.argsort(rejected_obs_chi2)[::-1] # Highest to lowest
            obs_indices_to_reject = chi2_indices_sorted[:max_number_of_rejections]
            reject_observation_flags = np.zeros_like(reject_observation_flags, dtype=bool)
            reject_observation_flags[obs_indices_to_reject] = True

        assert not np.any(reject_observation_flags & recover_observation_flags) # Check no recover & reject at same time
        self.accepted_observation_flags[reject_observation_flags] = False
        self.accepted_observation_flags[recover_observation_flags] = True


    def _cost_function(self,
                       residuals: np.ndarray,
                       weight_matrix: np.ndarray,):
        """
        Compute the cost function (normalized by number of observations)

        Args:
            residuals (np.ndarray): Flattened residuals vector (all, accepted + rejected)
            weight_matrix (np.ndarray): This is the adjusted weight matrix that takes into account rej. observations
            number_of_observations (int): Number of (accepted) observations

        Returns:
            float: Cost function value
        """
        cost = residuals @ weight_matrix @ residuals.T
        return cost / self.number_of_accepted_obs # Normalize by  number of observations

    def _correction_norm(self,
                         parameter_delta: np.ndarray,
                         parameter_covariance: np.ndarray,):
        """
        Calculate the correction norm value according to Milani & Gronchi (2010)

        Args:
            covariance_matrix (np.ndarray): Covariance matrix
            number_of_observations (int): Number of (accepted) observations

        Returns:
            float: correction norm
        """
        correction_norm = np.sqrt(
            parameter_delta.T @ np.linalg.inv(parameter_covariance) @ parameter_delta / self.number_of_accepted_obs
        )
        return correction_norm


    def perform_estimation(self):
        """
        Perform estimation with outlier rejection

        Returns:
            EstimationOutput: Output object of the tudat estimator
            ObservationCollection: Observation collection of accepted observations
            ObservationCollection: Observation collection of rejected observations
        """
        # Start iterations
        cost_function_previous = np.inf
        for iter in range(self.iterations):

            # Exclude observations by adjusting weight matrix
            modified_observation_collection = create_new_observation_collection(self.observation_collection)
            weight_matrix_update = self._get_weight_matrix()
            modified_observation_collection.set_full_weight_matrix(weight_matrix_update) # Overwrite original weight matrix

            # Define estmiation input
            pod_input = estimation_analysis.EstimationInput(
                observations_and_times=modified_observation_collection,
                convergence_checker=estimation_analysis.estimation_convergence_checker(
                    maximum_iterations=1  # Iterations are handled externally
                )
            )
            pod_input.define_estimation_settings(save_state_history_per_iteration=True)

            # Perform estimation
            pod_output = self.estimator.perform_estimation(pod_input)

            # Extract result for current iteration
            residuals = pod_output.residual_history[:, -1]
            parameter_change = pod_output.parameter_history[:, -1] - pod_output.parameter_history[:, 0]
            design_matrix = pod_output.design_matrix
            parameter_covariance = pod_output.covariance

            # Check first criteria for convergence: change in (normalized) cost function
            cost_function_current = self._cost_function(residuals, weight_matrix_update)
            criteria_1 = abs(cost_function_current - cost_function_previous) / cost_function_current < self.tolerance
            cost_function_previous = cost_function_current # Update cost function

            # Second criteria for convergence: normalized change in parameter values
            correction_norm = self._correction_norm(parameter_change, parameter_covariance)
            criteria_2 = correction_norm < self.tolerance

            if criteria_1 or criteria_2:
                self.converged = True

            if self.converged or iter == (self.iterations - 1):
                break

            if iter == int(self.iterations / 2): # Loosen tolerance if we are halfway through iterations
                self.tolerance *= 10

            # Calculate chi^2 values
            chi2_array = self._get_chi2_values(
                design_matrix,
                parameter_covariance,
                residuals,
                parameter_change,
            )

            # Select observations to reject
            self._update_flags(chi2_array)

        return pod_output

