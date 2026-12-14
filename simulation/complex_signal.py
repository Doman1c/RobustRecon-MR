import numpy as np


def apply_constant_phase(image, phase):
    phase_factor = np.exp(1j * phase)

    return image * phase_factor


def apply_linear_phase(image, kx=0.04, ky=0.02):
    """Apply a centered phase ramp in radians per pixel."""
    height, width = image.shape

    center_x = (width - 1) / 2
    center_y = (height - 1) / 2

    x = np.arange(width)
    y = np.arange(height)

    X, Y = np.meshgrid(x, y)

    phi = kx * (X - center_x) + ky * (Y - center_y)
    complex_image = image * np.exp(1j * phi)
    return complex_image


def sinusoidal_phantom(size=128, fx=4, fy=0):
    x = np.arange(size)
    y = np.arange(size)

    X, Y = np.meshgrid(x, y)
    sinusoidal_image = (1 + np.cos(2 * np.pi * (fx * X / size + fy * Y / size))) / 2
    return sinusoidal_image
