"""
Unit tests for photocenter correction calculations in photocenter_correction.py
"""
import pytest
from Code.data.photocenter_correction import (_calculate_offset_vector_spherical,
                                              _calculate_offset_fraction_spherical,
                                              _offset_vector_to_corrections,
                                              _retrieve_asteroid_diameter)
import numpy as np

TEST_CASES_MPC_NUMBERS = [21, 433, 779, 1000, 1337]

@pytest.fixture(scope='module')
def get_offset_frac_array():
    """
    Calculate the photocenter offset as a fraction of radius for a range of solar phase angles
    """
    solar_phase_angles = np.linspace(0, np.pi, 100)
    solar_phase_angles = solar_phase_angles[1:-2] # Remove boundaries as they cause singularities

    offset_frac_list = []
    for solar_phase_angle in solar_phase_angles:
        offset_frac_list.append( _calculate_offset_fraction_spherical(solar_phase_angle) )

    offset_frac_array = np.array(offset_frac_list)
    return offset_frac_array, solar_phase_angles

def test_photocenter_offset_norm_ranges(get_offset_frac_array):
    """
    Test range of photocenter offset fraction (between 0 and 1)
    """
    offset_frac_array, _ = get_offset_frac_array
    within_range = (offset_frac_array > 0) & (offset_frac_array < 1)
    assert np.all(within_range), 'Photocenter offset fractions not within range'

def test_photocenter_offset_norm_derivative(get_offset_frac_array):
    """
    Test if the derivative is positive
    """
    offset_frac_array, _ = get_offset_frac_array
    diffs = np.diff(offset_frac_array)
    assert np.all(diffs > 0), 'Photocenter offset fraction not increasing with solar phase angle'

def test_photocenter_offset_norm_wrt_polynomial(get_offset_frac_array):
    """
    Test if the calculation of the photocenter offset fraction is consistent with that of the polynomial approximation
    from Fuentes-Munoz et al.(2024)
    """
    offset_frac_array, solar_phase_angles = get_offset_frac_array
    poly = lambda x: -0.02384*x**3 + 0.05579*x**2 + 0.329*x # From reference paper
    offset_frac_list_poly = []
    for solar_phase_angle in solar_phase_angles:
        offset_frac_list_poly.append( poly(solar_phase_angle) )
    offset_frac_array_poly = np.array(offset_frac_list_poly)
    assert np.allclose(offset_frac_array, offset_frac_array_poly, atol=0.004) # Differ less than 0.4%

def test_photocenter_offset_norm_singularity():
    """
    Test that a zero phase angle is a singularity
    """
    solar_phase_angle = 0.0
    offset_frac = _calculate_offset_fraction_spherical(solar_phase_angle)
    assert np.isnan(offset_frac)


@pytest.mark.parametrize('mpc_number, diameter_from_lookup',[(433, 16.84),(799, 47.185),(3557, 23.60858589)])
def test_diameter_retrieval(mpc_number, diameter_from_lookup):
    """
    Test if diameters retrieved from SBDB are consistent with those from SBDB lookup for a number of test asteroids:
    433, 799, 3557. Diameters from lookup are given in km, calculated diameters are in meters
    """
    diameter_from_func = _retrieve_asteroid_diameter(mpc_number)
    # Convert diameter from function to km
    diameter_from_func /= 1000
    assert np.isclose(diameter_from_func, diameter_from_lookup, atol=1e-30)


def test_offset_vector_phase_angle_45_degrees():
    """Phase angle is computed correctly when the sun direction is 45 deg from the LOS"""
    asteroid_wrt_gaia = np.array([1.0e11, 0.0, 0.0])
    asteroid_wrt_sun = np.array([1.0e11, 1.0e11, 0.0])
    _, phase_angle = _calculate_offset_vector_spherical(asteroid_wrt_gaia, asteroid_wrt_sun, 1000.0)
    assert np.isclose(phase_angle, np.pi / 4)


def test_offset_vector_phase_angle_90_degrees():
    """Phase angle is pi/2 when LOS and sun direction are orthogonal"""
    asteroid_wrt_gaia = np.array([1.0e11, 0.0, 0.0])
    asteroid_wrt_sun = np.array([0.0, 1.0e11, 0.0])
    _, phase_angle = _calculate_offset_vector_spherical(asteroid_wrt_gaia, asteroid_wrt_sun, 1000.0)
    assert np.isclose(phase_angle, np.pi / 2)


def test_offset_vector_perpendicular_to_los():
    """Offset vector must lie in the plane of sky (dot product with LOS unit vector is zero)"""
    asteroid_wrt_gaia = np.array([2.0e11, 0.0, 0.0])
    asteroid_wrt_sun = np.array([1.0e11, 1.0e11, 0.0])
    offset_vec, _ = _calculate_offset_vector_spherical(asteroid_wrt_gaia, asteroid_wrt_sun, 50000.0)
    los_unit = asteroid_wrt_gaia / np.linalg.norm(asteroid_wrt_gaia)
    assert np.isclose(np.dot(offset_vec, los_unit), 0.0, atol=1e-30)


def test_offset_vector_zero_diameter():
    """Zero diameter produces a zero offset vector"""
    asteroid_wrt_gaia = np.array([1.0e11, 0.0, 0.0])
    asteroid_wrt_sun = np.array([5.0e10, 5.0e10, 0.0])
    offset_vec, _ = _calculate_offset_vector_spherical(asteroid_wrt_gaia, asteroid_wrt_sun, 0.0)
    assert np.allclose(offset_vec, 0.0)


def test_offset_vector_linear_scaling_with_diameter():
    """Offset vector magnitude scales linearly with diameter"""
    asteroid_wrt_gaia = np.array([2.0e11, 0.0, 0.0])
    asteroid_wrt_sun = np.array([1.0e11, 1.0e11, 0.0])
    offset_vec_1, _ = _calculate_offset_vector_spherical(asteroid_wrt_gaia, asteroid_wrt_sun, 1000.0)
    offset_vec_2, _ = _calculate_offset_vector_spherical(asteroid_wrt_gaia, asteroid_wrt_sun, 2000.0)
    assert np.allclose(offset_vec_2, 2.0 * offset_vec_1)


def test_offset_vector_magnitude_formula():
    """Offset magnitude equals (diameter/2 * offset_frac) / distance"""
    asteroid_wrt_gaia = np.array([2.0e11, 0.0, 0.0])
    asteroid_wrt_sun = np.array([1.0e11, 1.0e11, 0.0])
    diameter = 50000.0
    offset_vec, phase_angle = _calculate_offset_vector_spherical(
        asteroid_wrt_gaia, asteroid_wrt_sun, diameter
    )
    dist = np.linalg.norm(asteroid_wrt_gaia)
    offset_frac = _calculate_offset_fraction_spherical(phase_angle)
    expected_magnitude = (diameter / 2.0 * offset_frac) / dist
    assert np.isclose(np.linalg.norm(offset_vec), expected_magnitude)


def test_offset_vector_direction_90_degree_phase():
    """At 90-degree phase angle, offset points in the projected sun direction on the sky"""
    # LOS along x, sun along y,  offset should point in -y (toward sun projection)
    asteroid_wrt_gaia = np.array([1.0e11, 0.0, 0.0])
    asteroid_wrt_sun = np.array([0.0, 1.0e11, 0.0])
    offset_vec, _ = _calculate_offset_vector_spherical(asteroid_wrt_gaia, asteroid_wrt_sun, 10000.0)
    assert np.isclose(offset_vec[0], 0.0, atol=1e-30)
    assert offset_vec[1] < 0.0  # points toward sun projection
    assert np.isclose(offset_vec[2], 0.0, atol=1e-30)


def test_corrections_zero_offset_gives_zero():
    """Zero offset vector produces zero RA and Dec corrections"""
    ra_corr, dec_corr = _offset_vector_to_corrections(np.zeros(3), ra=0.5, dec=0.3)
    assert ra_corr == 0.0
    assert dec_corr == 0.0


def test_corrections_pure_ra_direction():
    """Offset purely along dir_ra produces only RA correction (no Dec)"""
    ra, dec = 0.0, 0.0
    # At ra=0, dec=0: dir_ra = [0, 1, 0]
    offset_vec = np.array([0.0, 1.0, 0.0])
    ra_corr, dec_corr = _offset_vector_to_corrections(offset_vec, ra, dec)
    assert np.isclose(dec_corr, 0.0)
    assert np.isclose(ra_corr, -1.0)


def test_corrections_pure_dec_direction():
    """Offset purely along dir_dec produces only Dec correction (no RA)"""
    ra, dec = 0.0, 0.0
    # At ra=0, dec=0: dir_dec = [0, 0, 1]
    offset_vec = np.array([0.0, 0.0, 1.0])
    ra_corr, dec_corr = _offset_vector_to_corrections(offset_vec, ra, dec)
    assert np.isclose(ra_corr, 0.0)
    assert np.isclose(dec_corr, -1.0)


def test_corrections_negative_sign_convention():
    """A positive projection onto dir_ra gives a negative RA correction"""
    ra, dec = 0.5, 0.3
    dir_ra = np.array([-np.sin(ra), np.cos(ra), 0.0])
    ra_corr, _ = _offset_vector_to_corrections(dir_ra, ra, dec)
    assert ra_corr < 0.0


def test_corrections_cos_dec_scaling():
    """RA correction is divided by cos(dec), so it grows at higher declinations"""
    ra = 0.0
    dec1 = 0.0
    dec2 = np.pi / 3  # 60 degrees
    # At ra=0, dir_ra = [0, 1, 0] regardless of dec, so dot product is the same
    offset_vec = np.array([0.0, 1.0, 0.0])
    ra_corr_1, _ = _offset_vector_to_corrections(offset_vec, ra, dec1)
    ra_corr_2, _ = _offset_vector_to_corrections(offset_vec, ra, dec2)
    assert np.isclose(ra_corr_2 / ra_corr_1, 1.0 / np.cos(dec2))


def test_corrections_known_values_ra_pi_half():
    """Manual verification: offset along x-axis at ra=pi/2, dec=0"""
    ra, dec = np.pi / 2, 0.0
    # dir_ra = [-1, 0, 0], dir_dec = [0, 0, 1]
    offset_vec = np.array([1.0, 0.0, 1.0])
    ra_corr, dec_corr = _offset_vector_to_corrections(offset_vec, ra, dec)
    # ra_corr = -dot([1,0,0], [-1,0,0]) / cos(0) = 1
    # dec_corr = -dot([1,0,0], [0,0,1]) = 0
    assert np.isclose(ra_corr, 1.0)
    assert np.isclose(dec_corr, -1.0)


def test_corrections_combined_offset():
    """Offset constructed as a linear combination of dir_ra and dir_dec decomposes correctly"""
    ra, dec = np.pi / 4, np.pi / 6
    dir_ra = np.array([-np.sin(ra), np.cos(ra), 0.0])
    dir_dec = np.array([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])
    # Build an offset with known projections: 2 along dir_ra, 3 along dir_dec
    offset_vec = 2.0 * dir_ra + 3.0 * dir_dec
    ra_corr, dec_corr = _offset_vector_to_corrections(offset_vec, ra, dec)
    assert np.isclose(ra_corr, -2.0 / np.cos(dec))
    assert np.isclose(dec_corr, -3.0)

