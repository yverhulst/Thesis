from tudatpy.dynamics import environment_setup
from tudatpy.dynamics import propagation_setup
from tudatpy.constants import ASTRONOMICAL_UNIT
from tudatpy.dynamics.propagation_setup.integrator import (CoefficientSets,
                                                           step_size_control_blockwise_scalar_tolerance,
                                                           standard_cartesian_state_element_blocks,
                                                           runge_kutta_fixed_step,
                                                           runge_kutta_variable_step,
                                                           adams_bashforth_moulton,
                                                           step_size_validation)
import numpy as np
import pandas as pd
from pathlib import Path
from tudatpy.astro.element_conversion import j2000_to_eclipj2000
from tudatpy.interface import spice
from simulations.config import DynamicsConfig, Integrator, FixedRKF, VariableRKF, ABM, EstimationConfig
from tudatpy.data.sbdb import SBDBquery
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

class DynamicsBuilder:

    def __init__(self,
                 config: DynamicsConfig,
                 mpc_number: int):
        """
        Class that builds the prerequisites for estimation/propagation

        Args:
            config (DynamicsConfig): Configuration object containing settings for dynamics
            mpc_number (int): MPC number of asteroid that is propagated/estimated
        """
        self.config = config
        self.mpc_number = mpc_number
        self.global_frame_origin = 'SSB'
        self.global_frame_orientation = 'J2000'
        self._load_kernels()
        self._load_perturber_data()

    def _load_kernels(self):
        """
        Load the JPL DE440 kernels
        """
        for kernel in KERNELS_TO_LOAD:
            spice.load_kernel(str(KERNEL_DIRECTORY / kernel))

    def _load_perturber_data(self):
        """
        Load perturber asteroid data including names and masses
        Returns:

        """
        # Load into dataframe
        perturbers = pd.read_csv(PERTURBER_FILE,
                                 delimiter=' ',
                                 names=['designation', 'mpc_number', 'spkid', 'gm'],)
        perturbers['gm'] *= ASTRONOMICAL_UNIT ** 3 / 86400 ** 2  # Convert to SI
        self.perturber_data = perturbers


    def build_system_of_bodies(self,
                               gaia_ephemeris_settings = None,
                               body_reference_ephemeris_settings = None,
                               body_rotation_model_settings = None,):
        """
        Build SystemOfBodies object

        Args:
            gaia_ephemeris_settings: If given, add Gaia and its ephemeris to bodies
            body_reference_ephemeris_settings: If given, add reference ephemeris to propagated/estimated body
            body_rotation_model_settings: If given, add rotation model to propagated/estimated body

        Returns:
            SystemOfBodies: SystemOfBodies object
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
        if self.config.small_body_perturbations != 0:

            # Option 1: first 16 bodies, option 2: all 373 bodies
            max_idx = 16 if self.config.small_body_perturbations == 1 else len(self.perturber_data)

            for i in range(max_idx):

                designation, mpc_number, spkid, gm = self.perturber_data.iloc[i]

                if int(mpc_number) == self.mpc_number:
                    continue  # Body is being estimated

                body_settings.add_empty_settings(designation)

                # Add ephemeris directly from spice
                if self.config.small_body_ephemeris_type == 0:
                    body_settings.get(designation).ephemeris_settings = environment_setup.ephemeris.direct_spice(
                        self.global_frame_origin, self.global_frame_orientation, str(spkid))

                # Use interpolated ephemerides
                else:
                    # Valid for large timespan around Gaia observation span
                    initial_time = DateTime(2013, 1, 1, 0, 0, 0).epoch()
                    final_time = DateTime(2023, 1, 1, 0, 0, 0).epoch()
                    step_size = 86400 # 1 day
                    interpolator_settings = lagrange_interpolation(
                        number_of_points=10,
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
        if self.config.small_body_perturbations == 3:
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
                                  termination_condition):
        """
        Build the propagator settings

        Args:
            bodies:

        Returns:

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

        if self.config.relativistic_eom in (0, 1):  # Point mass gravity type
            accelerations = {
                body: [propagation_setup.acceleration.point_mass_gravity()]
                for body in gravity_main_bodies
            }
            if self.config.sun_j2:
                accelerations['Sun'] = [propagation_setup.acceleration.spherical_harmonic_gravity(2, 0)]

            if self.config.relativistic_eom == 1:  # Schwarzschild term for sun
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

        if self.config.small_body_perturbations == 3:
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
            block_indices = (6,7) if isinstance(self.config, EstimationConfig) else (6,1) # 6x6 for variational equations + state column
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


def retrieve_asteroid_diameter(mpc_number):
    """
    Retrieve asteroid diameter from JPL SBDB

    Args:
        mpc_number (int): MPC number of asteroid:

    Returns:
        float: Diameter in meters
    """
    # Query SBDB
    sbdb = SBDBquery(mpc_number)

    # Option 1: diameter is in SBDB
    try:
        diameter = sbdb.diameter  # Meters

    except ValueError:
        # Option 2: approximate from H magnitude
        try:
            magnitude_absolute = sbdb.query['phys_par']['H']
            diameter = 1329000 / np.sqrt(0.125) * 10 ** (-0.2 * magnitude_absolute)  # Meters
        # Assume zero diameter if no data available
        except ValueError:
            diameter = 0
            print(f'No diameter for object {mpc_number}')

    assert diameter >= 0
    return diameter
