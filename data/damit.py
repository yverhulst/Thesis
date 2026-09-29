"""
Functionality to interact with DAMIT database and files
"""
from functools import cache
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import pandas as pd
from tudatpy.astro.time_representation import julian_day_to_seconds_since_epoch
import trimesh

# Constants
_DAMIT_PATH = Path.cwd() / 'data' / 'asteroid_shapes'


@cache
def damit_catalog() -> pd.DataFrame:
    """Table of all DAMIT models, with the MPC number and name of their asteroid attached"""
    asteroids = pd.read_csv(
        _DAMIT_PATH / 'tables' / 'asteroids.csv',
        dtype={'number': 'Int64'}
    )
    models = pd.read_csv(_DAMIT_PATH / 'tables' / 'asteroid_models.csv')

    return models.merge(
        asteroids[['id', 'number', 'name']].rename(columns={'number': 'mpc_number'}),
        how='left',
        left_on='asteroid_id',
        right_on='id',
        suffixes=('', '_asteroid')
    ).drop(columns='id_asteroid')


def find_best_models(min_quality_flag: float | None = 3,
                     has_size_info: bool = True) -> pd.DataFrame:
    """Get IDs of asteroid models which have a minimum quality flag above quality_flag"""
    if min_quality_flag is not None:
        if not 0 <= min_quality_flag <= 5:
            raise ValueError('min_quality_flag must be between 0 and 5')

    catalog = damit_catalog()

    # Filter models by quality flag
    if min_quality_flag is not None:
        models_filtered = catalog[catalog['quality_flag'] >= min_quality_flag]
    else:
        models_filtered = catalog

    # Select models which have a diameter or are calibrated (ie don't rely on external data for size)
    if has_size_info:
        models_filtered = models_filtered[
            (~pd.isna(models_filtered['equiv_diameter']) # Equivalent diameter is defined
            | (models_filtered['calibrated_size'] == 1))] # Or model has calibrated size

    # Filter models of the same asteroid to keep the best one
    models_filtered = (models_filtered
                       .sort_values(by='quality_flag', ascending=False)
                       .drop_duplicates(subset='asteroid_id', keep='first'))

    return models_filtered


class DamitModel:
    """
    Shape models from DAMIT database
    """
    def __init__(self,
                 mpc_number: int,
                 model_id: int | None = None,
                 diameter: float | None = None):
        """
        Initialize the DamitModel class

        Parameters
        ----------
        mpc_number : int
            MPC number of asteroid
        model_id : int
            Model ID to retrieve. If not provided, best model (highest quality flag) is retrieved for this asteroid
        diameter : float | None
            Volume-equivalent diameter (m) to scale the model to. The DAMIT size is only used if this is not given
        """
        self.mpc_number = mpc_number

        # Find the models available for the asteroid corresponding to this MPC number
        catalog = damit_catalog()
        available_models = catalog[catalog['mpc_number'] == mpc_number]

        if available_models.empty:
            raise LookupError(f'No models available for asteroid {mpc_number}')

        # Select best one (highest quality flag)
        if model_id is None:
            self.model = available_models.sort_values(by='quality_flag', ascending=False).iloc[0]

        # Select provided model
        else:
            if model_id not in available_models['id'].values:
                raise LookupError(f'Model {model_id} is not a model of asteroid {mpc_number}')
            self.model = available_models.loc[available_models['id'] == model_id].iloc[0]

        self.mesh = self._load_mesh(diameter)

    def _load_mesh(self, diameter: float | None = None) -> trimesh.Trimesh:
        """Load the polyhedral shape model of a DAMIT model, with its lengths scaled to meters"""
        shape_file = (_DAMIT_PATH / 'files' / f"asteroid_{self.model['asteroid_id']}"
                      / f"model_{self.model['id']}" / 'obj.txt')

        mesh = trimesh.load_mesh(shape_file, file_type='obj')
        mesh.fix_normals()
        mesh.fill_holes()
        assert mesh.is_watertight, 'Mesh is not watertight'

        # Scale mesh lengths to meters
        is_calibrated = self.model['calibrated_size']
        if diameter is None: # Only without a provided diameter is the DAMIT size used
            if not np.isnan(is_calibrated) and is_calibrated:
                mesh.apply_scale(1e3) # Model lengths are in km
                assert mesh.volume > 0, 'Volume is negative'
                return mesh

            if np.isnan(self.model['equiv_diameter']):
                raise LookupError(f"Model {self.model['id']} has no calibrated size and no equivalent diameter")
            diameter = self.model['equiv_diameter'] * 1e3

        # Volume of the mesh must be the same as sphere with equivalent diameter
        required_volume = 4/3 * np.pi * (diameter/2) ** 3
        mesh.apply_scale(np.cbrt(required_volume / mesh.volume))
        assert mesh.volume > 0, 'Volume is negative'

        return mesh

    def _ellipsoid_params(self) -> dict:
        """
        Fit an approximate ellipsoid to the detailed polyhedral shape model. It is assumed that the ellipsoid principal
        axes Z-axis aligns with that of the detailed shape model. An extra offset in the x-y plane must be computed to
        ensure consistency between the phase supplied by DAMIT and the ellipsoid axes

        Returns
        -------
        dict
            Semi-axes a, b, c (m) and the rotation about z from the shape model frame to the principal axes (rad)
        """
        # Principal axes of the equatorial block only, ascending so the first is the long axis
        inertia = self.mesh.moment_inertia # Units m5
        eig_val, eig_vec = np.linalg.eigh(inertia[:2, :2])
        ixx, iyy, izz = eig_val[0], eig_val[1], inertia[2, 2]

        # Convert moments of inertia to ellipsoid axes
        mass = self.mesh.volume # m3, density is not relevant
        a = np.sqrt((5.0 / (2.0 * mass)) * (iyy + izz - ixx))
        b = np.sqrt((5.0 / (2.0 * mass)) * (ixx + izz - iyy))
        c = np.sqrt((5.0 / (2.0 * mass)) * (ixx + iyy - izz))

        # Rotation about z from model frame to principal axes, wrapped to [-pi/2, pi/2) by symmetry
        offset = (np.arctan2(eig_vec[1, 0], eig_vec[0, 0]) + np.pi/2) % np.pi - np.pi/2

        return {'semi_axes': [a, b, c], 'principal_axis_offset': offset}

    def params(self) -> dict:
        """Get the rotation and ellipsoid parameters of this model, as keywords for EstimationInputs

        The offset between the shape model frame and the ellipsoid principal axes is folded into the
        initial rotation angle, so that the body-fixed frame is that of the principal axes.

        Returns
        -------
        dict
        """
        ellipsoid = self._ellipsoid_params()

        return {
            'semi_axes': ellipsoid['semi_axes'],
            'pole_longitude': np.deg2rad(self.model['lambda']),
            'pole_latitude': np.deg2rad(self.model['beta']),
            'rotation_period': self.model['period'] * 3600,
            'initial_rotation_epoch': julian_day_to_seconds_since_epoch(self.model['jd0']), # assume TDB?
            'initial_rotation_angle': np.deg2rad(self.model['phi0']) + ellipsoid['principal_axis_offset']
        }

    def plot(self,
             sphere: bool = False,
             sphere_diameter: float = None,
             ellipsoid: bool = True,
             ax: plt.Axes | None = None) -> plt.Axes:
        """Plot the polyhedral shape model of the asteroid, together with its fitted ellipsoid

        Both shapes are drawn in the body-fixed frame of the shape model, centred on the centre of mass
        that the ellipsoid is fitted about. Lengths are plotted in km.

        Parameters
        ----------
        sphere: bool, optional
            Overlay spherical model
        sphere_diameter: float, optional
            Diameter to use for the overlaid spherical model (may be different from that of the mesh)
        ellipsoid : bool
            Overlay the fitted ellipsoid on the polyhedral model
        ax : plt.Axes
            Existing 3D axes to plot on, created if not given

        Returns
        -------
        plt.Axes
        """
        if ax is None:
            _, ax = plt.subplots(subplot_kw={'projection': '3d'})

        # Faces of the polyhedron, relative to the centre of mass and in km
        vertices = (self.mesh.vertices - self.mesh.center_mass) / 1e3
        ax.add_collection3d(Poly3DCollection(
            vertices[self.mesh.faces],
            facecolor='grey',
            edgecolor='black',
            linewidth=0.1,
            alpha=0.5,
            label='Shape model'
        ))

        limit = np.abs(vertices).max()

        if ellipsoid:
            params = self._ellipsoid_params()
            a, b, c = np.array(params['semi_axes']) / 1e3
            limit = max(limit, a, b, c) # Ellipsoid can stick out of the polyhedron

            # Ellipsoid surface, in its own principal axes frame
            u, v = np.meshgrid(np.linspace(0, 2*np.pi, 61), np.linspace(0, np.pi, 31))
            x, y, z = a * np.cos(u) * np.sin(v), b * np.sin(u) * np.sin(v), c * np.cos(v)

            # Rotate the surface about z, back into the frame of the shape model
            angle = params['principal_axis_offset']
            x, y = np.cos(angle) * x - np.sin(angle) * y, np.sin(angle) * x + np.cos(angle) * y

            # Strides keep the curves smooth without drawing a line for every sample
            ax.plot_wireframe(x, y, z, rstride=3, cstride=5, color='red', linewidth=0.6, label='Fitted ellipsoid')

        if sphere:
            if sphere_diameter is None:
                sphere_diameter = np.cbrt(3/(4*np.pi)*self.mesh.volume)
            r = sphere_diameter / 2
            limit = max(limit, r)
            u, v = np.meshgrid(np.linspace(0, 2*np.pi, 61), np.linspace(0, np.pi, 31))
            x, y, z = r * np.cos(u) * np.sin(v), r * np.sin(u) * np.sin(v), r * np.cos(v)

            ax.plot_wireframe(x,y,z, rstride=3, cstride=5, color='blue', linewidth=0.6, label='Fitted sphere')

        # Equal aspect ratio, as the collection of faces does not scale the axes itself
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit))
        ax.set_box_aspect((1, 1, 1))

        ax.set_xlabel('x (km)')
        ax.set_ylabel('y (km)')
        ax.set_zlabel('z (km)')
        name = self.model['name']
        ax.set_title(f"({self.mpc_number}) {name}\nDAMIT model {self.model['id']}")
        ax.legend()

        return ax
