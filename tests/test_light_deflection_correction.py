"""
Unit tests for light deflection correction calculations in light_deflection_correction.py
"""
import numpy as np
from numpy.linalg import norm
from Code.data.light_deflection_correction import (
    _calculate_light_deflection,
    _deflection_vector_to_corrections,
)

# Constants
MU_BODY = 1.327e20 # Gravitational parameter of sun to use for tests

def test_light_deflection_zero_when_collinear():
    """Test that light deflection is zero when observer, asteroid and light bending body are in-line"""
    # Define positions to be on 1 line
    gaia = np.array([1.0e11, 0.0, 0.0])
    asteroid = np.array([3.0e11, 0.0, 0.0])
    body = np.array([0.0,    0.0, 0.0])
    offset_vec = _calculate_light_deflection(gaia, asteroid, body, MU_BODY)

    np.testing.assert_allclose(offset_vec, np.zeros(3), rtol=0, atol=1e-15)


def test_light_deflection_scales_linearly_with_mu():
    """Test that the offset vector scales with gravitational parameter"""
    # Some arbitrary configuration:
    gaia = np.array([1.5e11, 1e10, 0.0])
    asteroid = np.array([3.0e11, 0.0,  0.0])
    body = np.array([0.0,    0.0,  0.0])

    # Offset vectors with normal mu and 2x mu
    offset_vec1 = _calculate_light_deflection(gaia, asteroid, body, MU_BODY)
    offset_vec2 = _calculate_light_deflection(gaia, asteroid, body, 2 * MU_BODY)

    np.testing.assert_allclose(offset_vec1 * 2, offset_vec2, rtol=0, atol=1e-15)

def test_light_deflection_magnitude_scales_with_gaia_distance():
    """Magnitude of light deflection scales inversely with distance of observer to light-deflecting body"""
    gaia1 = np.array([1.0e11, 0.0, 0.0])
    gaia2 = 2 * gaia1 # Distance wrt sun doubles
    asteroid = np.array([0.0, 1.0e11, 0.0])
    body = np.array([0.0, 0.0, 0.0])

    # Light deflection magnitude with 1 and 2x Gaia distance to sun
    offset1 = norm(_calculate_light_deflection(gaia1, asteroid, body, MU_BODY))
    offset2 = norm(_calculate_light_deflection(gaia2, asteroid, body, MU_BODY))

    assert np.isclose(offset1, 2 * offset2, rtol=0, atol=1e-15)


def test_light_deflection_perpendicular_to_line_of_sight():
    """Test that the light deflection offset vector is perpendicular to line of sight"""
    gaia = np.array([1.5e11, 1e10, 0.0])
    asteroid = np.array([3.0e11, 0.0,  0.0])
    body = np.array([0.0,    0.0,  0.0])

    offset_vec = _calculate_light_deflection(gaia, asteroid, body, MU_BODY)
    line_of_sight = gaia - asteroid

    assert np.isclose(np.dot(line_of_sight, offset_vec), 0, rtol=0, atol=1e-14)


def test_light_deflection_points_away_from_body():
    """Light deflection vector should point away from light deflecting body (because of sign convention used)"""
    gaia = np.array([1.0e11, 0.0, 0.0]) # Points from sun to Gaia
    asteroid = np.array([0.0, 1.0e11, 0.0])
    body = np.array([0.0, 0.0, 0.0])
    offset_vec = _calculate_light_deflection(gaia, asteroid, body, MU_BODY)

    assert np.dot(offset_vec, gaia) > 0


def test_light_deflection_vector_in_common_plane():
    """Check that the light deflection vector is in the same plane as Gaia, asteroid, body"""
    gaia = np.array([1.0e11, 0.0, 0.0])
    asteroid = np.array([0.0, 1.0e11, 0.0])
    body = np.array([0.0, 0.0, 0.0])
    offset_vec = _calculate_light_deflection(gaia, asteroid, body, MU_BODY)
    # We check that the triple product of these vectors is zero
    triple_prod = np.dot(offset_vec, np.cross(gaia, asteroid))

    assert np.allclose(triple_prod, 0.0, rtol=0, atol=1e-15)


def test_singularity_at_opposition():
    """Deflection vector becomes undef. when source and observer are at opposite sides of deflecting body due to 0/0"""
    # Set Gaia position at +x, asteroid at -x
    gaia = np.array([1.0e11, 0, 0.0])
    asteroid = np.array([-1.0e11, 0.0, 0.0])
    body = np.array([0.0, 0.0, 0.0])
    offset_vec = _calculate_light_deflection(gaia, asteroid, body, MU_BODY)

    assert np.all(np.isnan(offset_vec))


def test_corrections_zero_for_zero_deflection():
    """Zero deflection vector should give zero ra/dec corrections"""
    ra_corr, dec_corr = _deflection_vector_to_corrections(0.5, 0.3, np.zeros(3))

    assert np.isclose(ra_corr, 0.0, rtol=0, atol=1e-15)
    assert np.isclose(dec_corr, 0.0, rtol=0, atol=1e-15)


def test_corrections_ra_only():
    """Test that deflection of increasing RA only corrects RA and leaves DEC unchanged"""
    # RA,DEC = 0,0. Direction of increasing RA is +y
    offset = 1e-9 # mas level
    offset_vec = np.array((0, offset, 0))
    ra_corr, dec_corr = _deflection_vector_to_corrections(0.0, 0.0, offset_vec)

    # Per small angle approximation, RA correction is approx. offset magnitude
    assert np.isclose(ra_corr, offset, rtol=0, atol=1e-15)
    assert np.isclose(dec_corr, 0.0, rtol=0, atol=1e-15)


def test_corrections_ra_only():
    """Test that deflection of increasing dec only corrects dec and leaves RA unchanged"""
    # RA,DEC = 0,0. Direction of increasing DEC is +z
    offset = 1e-9  # mas level
    offset_vec = np.array((0, 0, offset))
    ra_corr, dec_corr = _deflection_vector_to_corrections(0.0, 0.0, offset_vec)

    # Per small angle approximation, DEC correction is approx. offset magnitude
    assert np.isclose(ra_corr, 0.0, rtol=0, atol=1e-15)
    assert np.isclose(dec_corr, offset, rtol=0, atol=1e-15)


def test_corrections_angle_wrapping():
    """Test that a wrapping factor is included if RA > pi or dec > pi/2"""
    # Check RA
    offset = 1e-9
    offset_vec = np.array([0.0, -offset, 0.0])
    ra_corr, dec_corr = _deflection_vector_to_corrections(np.pi, 0.0, offset_vec)
    # Correction pushed RA in the other quadrant, should now be -pi-epsilon
    assert np.isclose(ra_corr, offset-2*np.pi, rtol=0, atol=1e-15)

    # Check DEC
    offset = 1e-9
    offset_vec = np.array((-offset, 0, 0))
    ra_corr, dec_corr = _deflection_vector_to_corrections(0.0, np.pi/2, offset_vec)
    # Went over the pole so RA should be flipped and Dec should pi-dec
    assert np.isclose(ra_corr, np.pi, rtol=0, atol=1e-15)
    assert np.isclose(dec_corr, -offset, rtol=0, atol=1e-15)



