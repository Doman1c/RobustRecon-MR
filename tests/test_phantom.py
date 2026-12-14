import numpy as np
import pytest

from simulation.phantom import circular_phantom, circular_phantom_vectorized, elliptical_phantom, multi_tissue_phantom, square_phantom


def test_square_phantom_shape():
    phantom = square_phantom(8, 4)

    assert phantom.shape == (8, 8)


def test_square_phantom_sum():
    phantom = square_phantom(8, 4)
    assert np.sum(phantom) == 16


def test_square_phantom_odd_size():
    phantom = square_phantom(7, 3)
    assert np.sum(phantom) == 9


def test_circular_phantom_equivalence():
    phantom1 = circular_phantom(128, 40)
    phantom2 = circular_phantom_vectorized(128, 40)

    assert np.array_equal(phantom1, phantom2)


def test_ellipse_circular_equivalence():
    size = 128
    a = b = 40

    phantom1 = elliptical_phantom(size, a, b)
    phantom2 = circular_phantom_vectorized(size, a)

    assert np.array_equal(phantom1, phantom2)


def test_multi_tissue_intensity():
    phantom = multi_tissue_phantom(128)
    expected = np.array([0, 0.4, 0.7, 0.8, 1.0])
    actual = np.unique(phantom)
    assert np.array_equal(expected, actual)


def test_multi_tissue_symmetry():
    size = 128
    phantom = multi_tissue_phantom(size)

    assert np.array_equal(phantom, np.fliplr(phantom))
    assert not np.array_equal(phantom, np.flipud(phantom))


def test_square_phantom_invalid_input():
    with pytest.raises(ValueError):
        square_phantom(-1, 4)

    with pytest.raises(ValueError):
        square_phantom(8, -1)

    with pytest.raises(ValueError):
        square_phantom(8, 10)
