from tudatpy.dynamics import environment_setup
from tudatpy.dynamics import propagation_setup
from tudatpy.constants import ASTRONOMICAL_UNIT
from tudatpy.dynamics.simulator import create_dynamics_simulator
from tudatpy.dynamics.propagation_setup.propagator import time_termination, non_sequential_termination
from tudatpy.dynamics.propagation_setup.integrator import (CoefficientSets,
                                                           step_size_control_blockwise_scalar_tolerance,
                                                           standard_cartesian_state_element_blocks,
                                                           runge_kutta_fixed_step,
                                                           runge_kutta_variable_step,
                                                           adams_bashforth_moulton,
                                                           step_size_validation)
from tudatpy.dynamics import parameters_setup
from tudatpy.estimation import observable_models_setup
import numpy as np
import pandas as pd
from pathlib import Path
from tudatpy.astro.element_conversion import j2000_to_eclipj2000
from tudatpy.interface import spice
from simulations.config import (
    DynamicsConfig,
    EstimationConfig,
    Integrator,
    FixedRKF,
    VariableRKF,
    ABM,
    RelativisticDynamics,
    SmallBodyPerturbations,
    SmallBodyEphemerisType,
    PhotocenterModel,
    LightDeflection,
    LightTimeCorrectionType,
    LightTimeCorrectionBodies, GaiaEphemerisOrigin,
)
from simulations.inputs import EstimationInputs
from tudatpy.astro.time_representation import DateTime
from tudatpy.math.interpolators import lagrange_interpolation, LagrangeInterpolatorBoundaryHandling, BoundaryInterpolationType

# SPICE kernels, in order:
KERNELS_TO_LOAD = (
    'jup348.bsp',
    'mar099s.bsp',
    'naif0012.tls',
    'nep097.bsp',
    'pck00011.tpc',
    'plu060.bsp',
    'sat459.bsp',
    'sb441-n373.bsp',
    'ura111xl-799.bsp',
    'de440.bsp',
    'gm_de440.tpc'
)
KERNEL_DIRECTORY = Path.cwd() /'data'/'ephemerides'
PERTURBER_FILE =  Path.cwd() /'data'/'ephemerides' / 'sb441gm.txt'
SUN_J2 = 2e-7 # source: Rozelot et al. 2017

class DynamicsSetup:

    def __init__(self,
                 config: DynamicsConfig,
                 mpc_number: int):
        """Build the prerequisites of the dynamical model for estimation/propagation.

        Parameters
        ----------
        config : DynamicsConfig
            Settings for the dynamics.
        mpc_number : int
            MPC number of the asteroid that is propagated/estimated.
        """
        self.config = config
        self.mpc_number = mpc_number
        self.global_frame_origin = 'SSB'
        self.global_frame_orientation = 'J2000'
        self._load_kernels()
        self._load_perturber_data()

    def _load_kernels(self):
        """Load the JPL DE440 kernels, replacing any kernels that are already loaded."""
        spice.clear_kernels() # Empty kernel pool

        for kernel in KERNELS_TO_LOAD:
            spice.load_kernel(str(KERNEL_DIRECTORY / kernel))

    def _load_perturber_data(self):
        """Load the perturbing asteroids from the SB441 dataset, with their designations and masses in SI units."""
        # Load into dataframe
        perturbers = pd.read_csv(PERTURBER_FILE,
                                 delimiter=' ',
                                 names=['designation', 'mpc_number', 'spkid', 'gm'],)
        perturbers['gm'] *= ASTRONOMICAL_UNIT ** 3 / 86400 ** 2  # Convert to SI
        self.perturber_data = perturbers

    def get_perturber_indices(self,
                              bodies) -> list[int]:
        """Get the indices (in order of the SB441 dataset) of the perturbing asteroids present in the environment.

        Parameters
        ----------
        bodies : SystemOfBodies
            Bodies making up the dynamical model.

        Returns
        -------
        list[int]
            Row indices in perturber_data of the perturbers that are part of the dynamical model.
        """
        bodies_in_model = set(bodies.list_of_bodies())
        return [i for i, designation in enumerate(self.perturber_data.designation) if designation in bodies_in_model]


    def build_system_of_bodies(self,
                               gaia_ephemeris_settings = None,
                               body_reference_ephemeris_settings = None,
                               body_rotation_model_settings = None,):
        """Build the SystemOfBodies, containing the major bodies, the perturbing asteroids and the estimated asteroid.

        Parameters
        ----------
        gaia_ephemeris_settings : EphemerisSettings, optional
            If given, added to the Gaia body.
        body_reference_ephemeris_settings : EphemerisSettings, optional
            If given, added to the propagated/estimated body.
        body_rotation_model_settings : RotationModelSettings, optional
            If given, added to the propagated/estimated body.

        Returns
        -------
        SystemOfBodies
            Bodies making up the dynamical model.
        """
        # Planets, pluto and moon
        main_bodies = [
            "Sun",
            "Mercury",
            "Venus",
            "Earth",
            "Moon",
            "Mars",
            "Jupiter",
            "Saturn",
            "Uranus",
            "Neptune",
            "Pluto"
        ]
        # Define planetary barycenters
        barycenters = [
            'Mercury Barycenter',
            'Venus Barycenter',
            'Mars Barycenter',
            'Jupiter Barycenter',
            'Saturn Barycenter',
            'Uranus Barycenter',
            'Neptune Barycenter',
            'Pluto Barycenter'
        ]

        body_settings = environment_setup.get_default_body_settings(
            main_bodies, self.global_frame_origin, self.global_frame_orientation  # Retrieves ephemeris from Spice
        )

        # Add barycenters of major planets to be used for propagation
        for body in barycenters:
            body_settings.add_empty_settings(body)
            body_settings.get(body).gravity_field_settings = environment_setup.gravity_field.central_spice(body)
            body_settings.get(body).ephemeris_settings = environment_setup.ephemeris.direct_spice(
                self.global_frame_origin, self.global_frame_orientation, body
            )

        # Reset grav. parameter to correspond with those from DE440 ephemeris
        for body in main_bodies:
            body_settings.get(body).gravity_field_settings = environment_setup.gravity_field.central_spice(
                body
            )

        # Add sun J2 term
        if self.config.sun_j2:
            body_settings.get('Sun').rotation_model_settings = environment_setup.rotation_model.spice(
                self.global_frame_orientation,
                'Sun frame',
                'IAU_Sun'
            )
            sun_c20_norm = -SUN_J2 / np.sqrt(5)
            body_settings.get('Sun').gravity_field_settings = environment_setup.gravity_field.spherical_harmonic(
                spice.get_body_gravitational_parameter('Sun'),
                spice.get_average_radius('Sun'),
                normalized_cosine_coefficients=np.array((1, 0, sun_c20_norm)).reshape(-1, 1),
                normalized_sine_coefficients=np.array((1, 0, 0)).reshape(-1, 1),
                associated_reference_frame='Sun frame'
            )

        # Add perturbers
        if self.config.small_body_perturbations is not SmallBodyPerturbations.NONE:

            max_idx = (16 if self.config.small_body_perturbations is SmallBodyPerturbations.MOST_MASSIVE_16
                       else len(self.perturber_data))

            for i in range(max_idx):

                designation, mpc_number, spkid, gm = self.perturber_data.iloc[i]

                if int(mpc_number) == self.mpc_number:
                    continue  # Body is being estimated

                body_settings.add_empty_settings(designation)

                # Add ephemeris directly from spice
                if self.config.small_body_ephemeris_type is SmallBodyEphemerisType.DIRECT_SPICE:
                    body_settings.get(designation).ephemeris_settings = environment_setup.ephemeris.direct_spice(
                        self.global_frame_origin, self.global_frame_orientation, str(spkid))

                # Use interpolated ephemerides
                else:
                    # Valid for large timespan around Gaia observation span
                    initial_time = DateTime(2005, 1, 1, 0, 0, 0).epoch()
                    final_time = DateTime(2030, 1, 1, 0, 0, 0).epoch()
                    step_size = 86400 # 1 day
                    interpolator_settings = lagrange_interpolation(
                        number_of_points=8,
                        boundary_interpolation=BoundaryInterpolationType.throw_exception_at_boundary,
                        lagrange_boundary_handling=LagrangeInterpolatorBoundaryHandling.lagrange_no_boundary_interpolation
                    )

                    body_settings.get(designation).ephemeris_settings = environment_setup.ephemeris.interpolated_spice(
                        initial_time,
                        final_time,
                        step_size,
                        self.global_frame_origin,
                        self.global_frame_orientation,
                        interpolator_settings,
                        str(spkid)
                    )

                # Add mass from SB441 dataset
                body_settings.get(designation).gravity_field_settings = environment_setup.gravity_field.central(
                    gravitational_parameter=gm
                )

        # Add ring model as ring in ecliptic x-y plane centered on the sun
        if self.config.small_body_perturbations is SmallBodyPerturbations.ALL_AND_RING:
            body_settings.add_empty_settings('Main-belt remaining mass')
            gm = 3.4e-11 * spice.get_body_gravitational_parameter('Sun')
            radius = 3.165 * ASTRONOMICAL_UNIT
            body_settings.get(
                'Main-belt remaining mass').gravity_field_settings = environment_setup.gravity_field.ring_model(
                gm, radius, 'Ring', True
            )
            body_settings.get(
                'Main-belt remaining mass').rotation_model_settings = environment_setup.rotation_model.constant_rotation_model(
                'J2000',
                'Ring',
                j2000_to_eclipj2000(),
            )
            body_settings.get('Main-belt remaining mass').ephemeris_settings = environment_setup.ephemeris.constant(
                np.zeros(6), 'Sun', self.global_frame_orientation
            )

        # Add asteroid
        body_settings.add_empty_settings(str(self.mpc_number))
        body_settings.get(str(self.mpc_number)).gravity_field_settings = environment_setup.gravity_field.central(0)

        if body_reference_ephemeris_settings is not None:
            body_settings.get(str(self.mpc_number)).ephemeris_settings = body_reference_ephemeris_settings

        if body_rotation_model_settings is not None:
            body_settings.get(str(self.mpc_number)).rotation_model_settings = body_rotation_model_settings

        # Add Gaia spacecraft
        body_settings.add_empty_settings('Gaia')

        if gaia_ephemeris_settings is not None:
            body_settings.get('Gaia').ephemeris_settings = gaia_ephemeris_settings

        return environment_setup.create_system_of_bodies(body_settings)


    def build_propagator_settings(self,
                                  bodies,
                                  initial_state,
                                  initial_time,
                                  termination_condition,
                                  variational_equations: bool = False,
                                  number_of_consider_parameters: int = 0):
        """Build the translational propagator settings, with the accelerations and integrator set by the config.

        Parameters
        ----------
        bodies : SystemOfBodies
            Bodies making up the dynamical model.
        initial_state : np.ndarray
            State vector at the initial time (barycentric J2000).
        initial_time : float
            Epoch corresponding to the initial state.
        termination_condition : PropagationTerminationSettings
            Condition on which the propagation is terminated.
        variational_equations : bool, optional
            Whether variational equations are propagated alongside the state, which changes the shape of the state
            to which step size control is applied, by default False.
        number_of_consider_parameters : int, optional
            Number of consider parameters, which add sensitivity columns to the variational equations, by default 0.

        Returns
        -------
        TranslationalStatePropagatorSettings
            Settings defining the propagation.
        """
        central_bodies = [self.global_frame_origin]
        bodies_to_propagate = [str(self.mpc_number)]

        # Define gravitational acceleration of main bodies
        gravity_main_bodies = ['Sun',
                               'Mercury Barycenter',
                               'Venus Barycenter',
                               'Earth',
                               'Moon',
                               'Mars Barycenter',
                               'Jupiter Barycenter',
                               'Saturn Barycenter',
                               'Uranus Barycenter',
                               'Neptune Barycenter',
                               'Pluto Barycenter', ]

        if self.config.relativistic_eom in (RelativisticDynamics.NONE, RelativisticDynamics.SCHWARZSCHILD):
            accelerations = {
                body: [propagation_setup.acceleration.point_mass_gravity()]
                for body in gravity_main_bodies
            }
            if self.config.sun_j2:
                accelerations['Sun'] = [propagation_setup.acceleration.spherical_harmonic_gravity(2, 0)]

            if self.config.relativistic_eom is RelativisticDynamics.SCHWARZSCHILD:
                accelerations['Sun'] += [propagation_setup.acceleration.relativistic_correction(
                    use_schwarzschild=True, use_de_sitter=False, use_lense_thirring=False
                )]

        else:  # EIH type
            accelerations = {
                body: [propagation_setup.acceleration.einstein_infeld_hofmann()]
                for body in gravity_main_bodies
            }

        # Add gravitational perturbations from asteroid perturbers
        perturbing_bodies = list(set(self.perturber_data.designation) & set(bodies.list_of_bodies()))
        for body in perturbing_bodies:
            accelerations[body] = [propagation_setup.acceleration.point_mass_gravity()]

        if self.config.small_body_perturbations is SmallBodyPerturbations.ALL_AND_RING:
            accelerations['Main-belt remaining mass'] = [propagation_setup.acceleration.ring_gravity()]

        # Create acceleration model
        acceleration_settings = {str(self.mpc_number): accelerations}

        acceleration_models = propagation_setup.create_acceleration_models(
            bodies, acceleration_settings, bodies_to_propagate, central_bodies
        )

        # Setup integrator
        integrator_config = self.config.integrator
        if isinstance(integrator_config, FixedRKF):
            # Fixed RKF integrator
            integrator_settings = runge_kutta_fixed_step(
                integrator_config.step_size,
                integrator_config.coefficient_set,
                integrator_config.order_to_use
            )
        elif isinstance(integrator_config, VariableRKF): # Variable RKF
            # Apply tolerances on norm of position and velocity
            # 6x6 for variational equations + 6xN sensitivity to consider parameters + state column (last column)
            block_indices = (6, 7 + number_of_consider_parameters) if variational_equations else (6,1)
            step_size_control = step_size_control_blockwise_scalar_tolerance(
                block_indices=standard_cartesian_state_element_blocks(*block_indices),
                relative_error_tolerance=integrator_config.rtol,
                absolute_error_tolerance=integrator_config.atol,
            )
            validation_settings = step_size_validation(integrator_config.min_step, integrator_config.max_step)

            integrator_settings = runge_kutta_variable_step(
                integrator_config.initial_step,
                integrator_config.coefficient_set,
                step_size_control,
                validation_settings
            )

        elif isinstance(integrator_config, ABM):  #Adams-Bashforth-Moulton
            integrator_settings = adams_bashforth_moulton(
                integrator_config.initial_step,
                integrator_config.min_step,
                integrator_config.max_step,
                integrator_config.rtol,
                integrator_config.atol
            )# Order settings (min = 6, max = 11) and bandwith are default

        else:
            raise TypeError

        propagator_settings = propagation_setup.propagator.translational(
            central_bodies=central_bodies,
            acceleration_models=acceleration_models,
            bodies_to_integrate=bodies_to_propagate,
            initial_states=initial_state,
            initial_time=initial_time,
            integrator_settings=integrator_settings,
            termination_settings=termination_condition,
        )

        return propagator_settings


class EstimationSetup:

    def __init__(self,
                 config: EstimationConfig,
                 inputs: EstimationInputs):
        """Class that contains methods for setting up an estimation run.

        Parameters
        ----------
        config : EstimationConfig
            Settings for the estimation.
        inputs : EstimationInputs
            Data of the asteroid that is estimated.
        """
        self.config = config
        self.inputs = inputs
        self.dynamics = DynamicsSetup(config.dynamics, inputs.mpc_number)

    def build_system_of_bodies(self):
        """Build the SystemOfBodies for an estimation.
        Adds Gaia ephemeris, asteroid reference ephemeris and asteroid rotation model if present.

        Returns
        -------
        SystemOfBodies
            The environment to be used in estimation
        """
        # Propagate the initial state using the dynamics configuration to get a reference ephemeris
        bodies = self.dynamics.build_system_of_bodies()
        termination_condition = non_sequential_termination(
            time_termination(self.config.propagation_end, terminate_exactly_on_final_condition=True),
            time_termination(self.config.propagation_start, terminate_exactly_on_final_condition=True)
        )
        propagator_settings = self.dynamics.build_propagator_settings(
            bodies, self.inputs.initial_state, self.inputs.initial_time, termination_condition, False
        )
        simulator = create_dynamics_simulator(bodies, propagator_settings)
        state_history = simulator.state_history

        reference_ephemeris_settings = environment_setup.ephemeris.tabulated(
            state_history, 'SSB', 'J2000'
        )

        # Build the rotation model from the rotational parameters, if the asteroid has them
        rotation_model_settings = None
        if self.inputs.rotation_period is not None:

            # Anti-clockwise rotation of a vector around the Y- and Z-axis
            rotation_y = lambda a: np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            rotation_z = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

            # Initial orientation (follows defnition of DAMIT documenation)
            initial_orientation = (rotation_z(self.inputs.initial_rotation_angle).T
                                   @ rotation_y(np.pi / 2 - self.inputs.pole_latitude).T
                                   @ rotation_z(self.inputs.pole_longitude).T
                                   @ j2000_to_eclipj2000()) # Because inertial frame is always J2000

            # Note: YORP neglected in this simple rotation model
            rotation_model_settings = environment_setup.rotation_model.simple(
                base_frame='J2000',
                target_frame=f'body_fixed_frame_{self.inputs.mpc_number}',
                initial_orientation=initial_orientation,
                initial_time=self.inputs.initial_rotation_epoch,
                rotation_rate=2 * np.pi / self.inputs.rotation_period,
            )

        gaia_geocentric = True if self.config.gaia_ephemeris is GaiaEphemerisOrigin.EARTH else False
        return self.dynamics.build_system_of_bodies(
            self.inputs.astrometry.get_gaia_ephemeris_settings(gaia_geocentric),
            reference_ephemeris_settings,
            rotation_model_settings,
        )

    def build_propagator_settings(self,
                                  bodies):
        """Build the propagator settings for an estimation.
        State estimated at estimation epoch, somewhere in between start and end epoch.
        Initial guess retrieved from reference ephemeris.

        Parameters
        ----------
        bodies : SystemOfBodies
            Estimation environment

        Returns
        -------
        TranslationalStatePropagatorSettings
            Settings defining the propagation.
        """
        initial_state_guess = bodies.get(str(self.inputs.mpc_number)).ephemeris.cartesian_state(
            self.config.estimation_epoch)

        termination_forward = propagation_setup.propagator.time_termination(
            self.config.propagation_end, terminate_exactly_on_final_condition=True
        )
        termination_backward = propagation_setup.propagator.time_termination(
            self.config.propagation_start, terminate_exactly_on_final_condition=True
        )
        termination_condition = propagation_setup.propagator.non_sequential_termination(
            termination_forward, termination_backward
        )

        number_of_consider_parameters = (
            len(self.dynamics.get_perturber_indices(bodies)) if self.config.consider_covariance else 0
        )
        return self.dynamics.build_propagator_settings(
            bodies, initial_state_guess, self.config.estimation_epoch, termination_condition, variational_equations=True,
            number_of_consider_parameters=number_of_consider_parameters
        )

    def build_parameters(self,
                         propagator_settings,
                         bodies):
        """Set up the parameters to estimate.

        Parameters
        ----------
        propagator_settings : TranslationalStatePropagatorSettings
            Settings defining the propagation.
        bodies : SystemOfBodies
            Bodies making up the dynamical model.

        Returns
        -------
        EstimatableParameterSet
            Parameters that are estimated.
        """
        # Add initial states
        parameter_settings = parameters_setup.initial_states(
            propagator_settings, bodies
        )
        # TODO: add other estimatable parameters

        # Add perturber masses as consider parameters (same order as consider covariance)
        consider_parameter_settings = []
        if self.config.consider_covariance:
            perturber_designations = self.dynamics.perturber_data.designation
            consider_parameter_settings = [
                parameters_setup.gravitational_parameter(perturber_designations[i])
                for i in self.dynamics.get_perturber_indices(bodies)
            ]

        parameters_to_estimate = parameters_setup.create_parameter_set(
            parameter_settings, bodies, propagator_settings, consider_parameters_names=consider_parameter_settings
        )
        return parameters_to_estimate

    def build_consider_covariance(self,
                                  bodies) -> np.ndarray:
        """Select the covariance of the perturber masses that are part of the dynamical model from the full consider
        covariance in the inputs.

        Parameters
        ----------
        bodies : SystemOfBodies
            Bodies making up the dynamical model.

        Returns
        -------
        np.ndarray
            Consider covariance in the same order as the consider parameters (0x0 if consider covariance is off).
        """
        if not self.config.consider_covariance:
            return np.zeros((0, 0))

        if self.inputs.consider_covariance is None:
            raise ValueError('Consider covariance enabled, but no consider covariance matrix provided in the inputs')

        full_consider_covariance = np.asarray(self.inputs.consider_covariance)
        if full_consider_covariance.shape[0] != len(self.dynamics.perturber_data):
            raise ValueError(f'Consider covariance must be of size {len(self.dynamics.perturber_data)} '
                             f'(number of asteroids in SB441 dataset)')

        indices = self.dynamics.get_perturber_indices(bodies)
        return full_consider_covariance[np.ix_(indices, indices)]

    def build_astrometry(self,
                         bodies):
        """Applies filtering and correction according to the Estimation configuration options. Copies the astrometry
         container from the inputs and returns a new filtered/corrected instance.

        Parameters
        ----------
        bodies : SystemOfBodies
            Estimation environment

        Returns
        -------
        GaiaAstrometry
            The Gaia astrometry container, with filtered and corrected observations according to configuration
        """
        astrometry = self.inputs.astrometry.copy() # To avoid mutation in inputs

        # Filter by epochs
        astrometry.apply_filters(
            epoch_start = self.config.observation_start,
            epoch_end = self.config.observation_end,
        )

        # Define bodies that exert gravitational light bending
        if self.config.light_bending_bodies is LightDeflection.NONE:
            light_bending_bodies = None
        elif self.config.light_bending_bodies is LightDeflection.SUN_ONLY:
            light_bending_bodies = ['Sun']
        else:
            light_bending_bodies = ['Sun', 'Mercury', 'Venus', 'Earth', 'Moon', 'Mars','Jupiter','Saturn','Uranus',
                                    'Neptune','Pluto']

        mpc_number = self.inputs.mpc_number
        if self.config.photocenter_model is PhotocenterModel.NONE:
            body_dimensions = None
        elif self.config.photocenter_model is PhotocenterModel.SPHERICAL:
            body_dimensions = self.inputs.diameter / 2
        else:
            body_dimensions = list(self.inputs.semi_axes)

        astrometry.apply_corrections(
            bodies = bodies,
            light_deflection_bodies = light_bending_bodies,
            photocenter_body_dimensions = {mpc_number: body_dimensions} if body_dimensions is not None else None,
        )

        return astrometry

    def build_observation_models(self,
                                 observation_collection):
        """Set up the angular position observation models, with the light time correction set by the config.

        Parameters
        ----------
        observation_collection : ObservationCollection
            Observations, used to retrieve the LinkDefinition.

        Returns
        -------
        list[ObservationModelSettings]
            Observation model for each set of link ends.
        """
        observation_settings_list = []

        # Retrieve link definition from observation collection
        link_list = list(
            observation_collection.get_link_definitions_for_observables(
                observable_type=observable_models_setup.model_settings.angular_position_type
            )
        )

        # Apply light time correction
        light_time_correction_settings = []
        if self.config.light_time_correction_bodies is LightTimeCorrectionBodies.SUN_ONLY:
            bodies = ['Sun']
        else:
            bodies = ['Sun','Mercury','Venus','Earth','Moon','Mars','Jupiter','Saturn','Uranus','Neptune','Pluto']

        if self.config.light_time_correction_type is LightTimeCorrectionType.FIRST_ORDER:
            light_time_correction_settings.append(
                observable_models_setup.light_time_corrections.first_order_relativistic_light_time_correction(
                    perturbing_bodies = bodies
                )
            )
        elif self.config.light_time_correction_type is LightTimeCorrectionType.SECOND_ORDER:
            light_time_correction_settings.append(
                observable_models_setup.light_time_corrections.approximated_second_order_relativistic_light_time_correction(
                    perturbing_bodies = bodies
                )
            )

        # Create list of observation model settings
        for link in link_list:
            observation_settings_list.append(
                observable_models_setup.model_settings.angular_position(
                    link_ends = link, light_time_correction_settings=light_time_correction_settings )
            )
        return observation_settings_list
