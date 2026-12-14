import numpy as np


def square_phantom(size, square_size):
    if square_size > size:
        raise ValueError("square_size must be less than or equal to size")
    if square_size <= 0:
        raise ValueError("square_size must be at least 1")
    if size <= 0:
        raise ValueError("size must be at least 1")
    phantom = np.zeros((size, size))
    start = (size - square_size) // 2
    end = start + square_size
    phantom[start:end, start:end] = 1

    return phantom


def circular_phantom(size, radius):
    phantom = np.zeros((size, size))
    center = (size - 1) / 2
    radius_squared = radius ** 2
    for i in range(size):
        for j in range(size):
            if (j - center) ** 2 + (i - center) ** 2 <= radius_squared:
                phantom[i, j] = 1

    return phantom


def circular_phantom_vectorized(size, radius):
    phantom = np.zeros((size, size))

    center = (size - 1) / 2

    x = np.arange(size)
    y = np.arange(size)
    X, Y = np.meshgrid(x, y)
    squared_distances = (X - center) ** 2 + (Y - center) ** 2
    mask = squared_distances <= radius ** 2
    phantom[mask] = 1

    return phantom


def elliptical_phantom(size=128, a=30, b=50):
    phantom = np.zeros((size, size))

    center = (size - 1) / 2

    x = np.arange(size)
    y = np.arange(size)
    X, Y = np.meshgrid(x, y)
    mask = ((X - center) ** 2) / (a ** 2) + ((Y - center) ** 2) / (b ** 2) <= 1
    phantom[mask] = 1

    return phantom


def ellipse_mask(X, Y, center_x, center_y, a, b):
    # Calculate and return the mask
    mask = ((X - center_x) ** 2) / (a ** 2) + ((Y - center_y) ** 2) / (b ** 2) <= 1
    return mask


def multi_tissue_phantom(size=128):
    """Nested ellipses with fixed pixel radii, designed for a 128 x 128 grid."""
    phantom = np.zeros((size, size))
    center = (size - 1) / 2

    x = np.arange(size)
    y = np.arange(size)
    X, Y = np.meshgrid(x, y)

    tissues = [
        (0, 0, 45, 55, 0.8),
        (0, 0, 35, 45, 0.4),
        (-15, -5, 10, 20, 0.7),
        (15, -5, 10, 20, 0.7),
        (0, 25, 8, 8, 1.0)
    ]

    for dx, dy, a, b, intensity in tissues:
        tissue_center_x = center + dx
        tissue_center_y = center + dy
        mask = ellipse_mask(X, Y, tissue_center_x, tissue_center_y, a, b)
        phantom[mask] = intensity

    return phantom
