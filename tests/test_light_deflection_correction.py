import numpy as np
import pandas as pd
from unittest.mock import MagicMock
from numpy.linalg import norm
from Code.data.light_deflection_correction import (
    _calculate_light_deflection,
    _deflection_vector_to_corrections,
)

# ── _calculate_light_deflection ───────────────────────────────────────────────

def test_light_deflection_returns_3d_vector():
    """Result should be a 3-element vector"""
    gaia     = np.array([1.5e11, 1e10, 0.0])
    asteroid = np.array([3.0e11, 0.0,  0.0])
    body     = np.array([0.0,    0.0,  0.0])
    result = _calculate_light_deflection(gaia, asteroid, body, mu_body=1.327e20)
    assert result.shape == (3,)


def test_light_deflection_zero_when_collinear():
    """Deflection is zero when body, asteroid and Gaia are all collinear (r_eA X r_oA) = 0"""
    # All on the x-axis: r_ea × r_oa = 0 → numerator = 0
    gaia     = np.array([1.0e11, 0.0, 0.0])
    asteroid = np.array([3.0e11, 0.0, 0.0])
    body     = np.array([0.0,    0.0, 0.0])
    result = _calculate_light_deflection(gaia, asteroid, body, mu_body=1.327e20)
    assert np.allclose(result, 0.0)


def test_light_deflection_scales_linearly_with_mu():
    """Doubling the gravitational parameter should double the deflection"""
    gaia     = np.array([1.5e11, 1e10, 0.0])
    asteroid = np.array([3.0e11, 0.0,  0.0])
    body     = np.array([0.0,    0.0,  0.0])
    mu = 1.327e20
    result_1x = _calculate_light_deflection(gaia, asteroid, body, mu)
    result_2x = _calculate_light_deflection(gaia, asteroid, body, 2 * mu)
    assert np.allclose(result_2x, 2 * result_1x)


def test_light_deflection_perpendicular_to_observation_direction():
    """Deflection vector must be perpendicular to r_upper (Gaia − asteroid), due to cross product with r_upper"""
    gaia     = np.array([1.5e11, 1e10, 0.0])
    asteroid = np.array([3.0e11, 0.0,  0.0])
    body     = np.array([0.0,    0.0,  0.0])
    result = _calculate_light_deflection(gaia, asteroid, body, mu_body=1.327e20)
    r_upper = gaia - asteroid
    assert np.isclose(np.dot(result, r_upper), 0.0, atol=1e-10)

def test_singularity_at_opposition():
    """Deflection vector becomes undef. when source and observer are at opposite sides of deflecting body due to 0/0"""
    gaia = np.array([1.0e11, 0, 0.0])
    asteroid = np.array([-1.0e11, 0.0, 0.0])
    body = np.array([0.0, 0.0, 0.0])
    result = _calculate_light_deflection(gaia, asteroid, body, mu_body=1.327e20)
    assert np.all(np.isnan(result))

def test_light_deflection_direction():
    """Light deflection vector should point away from light deflecting body"""
    gaia = np.array([1.0e11, 0.0, 0.0])
    asteroid = np.array([0.0, 1.0e11, 0.0])
    body = np.array([0.0, 0.0, 0.0])
    result = _calculate_light_deflection(gaia, asteroid, body, mu_body=1.327e20)
    assert np.dot(result, gaia) > 0

def test_light_deflection_vector_in_common_plane():
    """Check that the light deflection vector is in the same plane as Gaia, asteroid, body"""
    gaia = np.array([1.0e11, 0.0, 0.0])
    asteroid = np.array([0.0, 1.0e11, 0.0])
    body = np.array([0.0, 0.0, 0.0])
    result = _calculate_light_deflection(gaia, asteroid, body, mu_body=1.327e20)
    triple_prod = np.dot(result, np.cross(gaia, asteroid))
    assert np.allclose(triple_prod, 0.0, atol=1e-15)

def test_light_deflection_magnitude_scales_with_gaia_distance():
    """Magnitude of light deflection scales inversely with distance of observer to light-deflecting body"""
    gaia1 = np.array([1.0e11, 0.0, 0.0])
    gaia2 = 2 * gaia1
    asteroid = np.array([0.0, 1.0e11, 0.0])
    body = np.array([0.0, 0.0, 0.0])
    result1 = _calculate_light_deflection(gaia1, asteroid, body, mu_body=1.327e20)
    result2 = _calculate_light_deflection(gaia2, asteroid, body, mu_body=1.327e20)
    assert np.allclose(norm(result1), 2 * norm(result2), atol=1e-15)

# ── _deflection_vector_to_corrections ─────────────────────────────────────────

def test_corrections_zero_for_zero_deflection():
    """Zero deflection vector should give zero ra/dec corrections"""
    ra_corr, dec_corr = _deflection_vector_to_corrections(0.5, 0.3, np.zeros(3))
    assert np.isclose(ra_corr, 0.0)
    assert np.isclose(dec_corr, 0.0)


def test_corrections_transverse_ra_deflection():
    """Small deflection in +y at (ra,dec)=(0,0) produces same correction in right ascension"""
    # At (0, 0) the observation direction is along x; y is the local RA direction.
    # observed = -[1, 0, 0], true ≈ -[1, -ε, 0] → ra_true ≈ ε, dec_true = 0
    epsilon = 1e-9
    ra_corr, dec_corr = _deflection_vector_to_corrections(0.0, 0.0, np.array([0.0, epsilon, 0.0]))
    assert np.isclose(ra_corr, epsilon, rtol=1e-6)
    assert np.isclose(dec_corr, 0.0, atol=1e-15)


def test_corrections_transverse_dec_deflection():
    """Small deflection in +z at (ra, dec)=(0,0) produces same correction in declination"""
    # z is the local dec direction; a z-deflection shifts only declination.
    epsilon = 1e-9
    ra_corr, dec_corr = _deflection_vector_to_corrections(0.0, 0.0, np.array([0.0, 0.0, epsilon]))
    assert np.isclose(ra_corr, 0.0, atol=1e-15)
    assert np.isclose(dec_corr, epsilon, rtol=1e-6)


def test_corrections_radial_deflection_gives_zero():
    """At (ra=0, dec=0), a deflection along the observation direction (x) produces no correction"""
    # A radial shift moves the unit vector along itself; the recovered direction is unchanged.
    ra_corr, dec_corr = _deflection_vector_to_corrections(0.0, 0.0, np.array([1e-6, 0.0, 0.0]))
    assert np.isclose(ra_corr, 0.0, atol=1e-12)
    assert np.isclose(dec_corr, 0.0, atol=1e-12)


def test_corrections_angle_wrapping():
    """Check that corrections include angle wrapping"""
    epsilon = 1e-9
    deflection_vector = np.array([0.0, -epsilon, 0.0])
    ra_corr, dec_corr = _deflection_vector_to_corrections(np.pi, 0.0, deflection_vector)
    # Correction pushed RA in the other quadrant, should now be -pi-epsilon
    assert abs(ra_corr) > np.pi


