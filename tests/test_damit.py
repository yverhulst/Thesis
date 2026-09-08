"""Tests for DAMIT shape model functionality"""
import pytest
import numpy as np
import trimesh
from data.damit import DamitModel, find_best_models

SEMI_AXES = (3000.0, 2000.0, 1000.0) # m, a > b so the long equatorial axis is unambiguous


def _make_model(angle: float) -> DamitModel:
    """Make a DamitModel whose mesh is an ellipsoid with SEMI_AXES, rotated by angle (rad) about z"""
    mesh = trimesh.creation.icosphere(subdivisions=4)
    mesh.apply_scale(SEMI_AXES)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(angle, (0, 0, 1)))

    model = object.__new__(DamitModel) # Bypass init, which needs a real DAMIT model
    model.mesh = mesh
    return model


def test_principal_axis_offset():
    """Test that the offset of a rotated ellipsoid is recovered, together with its semi-axes"""
    params = _make_model(0.3)._ellipsoid_params()

    assert params['principal_axis_offset'] == pytest.approx(0.3, abs=1e-6)
    np.testing.assert_allclose(params['semi_axes'], SEMI_AXES, rtol=1e-2)


def test_principal_axis_offset_wrapping():
    """Test that offsets are wrapped to [-pi/2, pi/2), as the ellipsoid axes are symmetric under a half turn"""
    offset = _make_model(0.3 - np.pi)._ellipsoid_params()['principal_axis_offset']

    assert offset == pytest.approx(0.3, abs=1e-6)

@pytest.mark.parametrize("params", [(13, 5909), (118, 4397)]) # Verified on website
def test_init_loads_best_model(params):
    """Test for some asteroid that it loads the best model"""
    mpc_number, model_id = params
    damit_model = DamitModel(mpc_number, diameter=1) # Fake diameter

    assert damit_model.model['id'] == model_id # Checked via DAMIT website

def test_find_best_models():
    """Test that search for best models returns expected results"""
    model_list = find_best_models(min_quality_flag=3, has_size_info=True)

    assert np.all(model_list['quality_flag'] >= 3)

    assert np.all(
        (np.isfinite(model_list['equiv_diameter']))
        | (model_list['calibrated_size'] == 1)
    )

def test_raises_when_no_model_found():
    """Test that an asteroid with no damit model raises"""
    with pytest.raises(LookupError):
        DamitModel(3557)


def test_raises_when_model_id_not_found():
    """Test that an error is raised when model ID does not correspond to asteroid"""
    with pytest.raises(LookupError):
        DamitModel(mpc_number=1, model_id=6000)


def test_provided_diameter_used_over_damit_size():
    """Test that a provided diameter is used over the size known on DAMIT"""
    damit_model = DamitModel(mpc_number = 1, diameter = 500000)

    expected_volume = (4/3) * np.pi * (500000/2) **3

    assert np.isclose(damit_model.mesh.volume, expected_volume, rtol=1e-2)


def test_damit_size_used_without_provided_diameter():
    """Test that the size known on DAMIT is used when no diameter is provided"""
    damit_model = DamitModel(mpc_number = 1)

    expected_volume = (4/3) * np.pi * (938000/2) **3

    assert np.isclose(damit_model.mesh.volume, expected_volume, rtol=1e-2)