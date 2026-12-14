import numpy as np

SPATIAL = (-2, -1)  # (readout, PE), never shift a leading coil or batch axis


def fft2c(image):
    # Step 1: Shift
    image_shifted = np.fft.ifftshift(image, axes=SPATIAL)
    # Step 2: Fourier transform
    kspace = np.fft.fft2(image_shifted, axes=SPATIAL, norm="ortho")
    # Step 3: Shift back
    centered_kspace = np.fft.fftshift(kspace, axes=SPATIAL)
    return centered_kspace

def ifft2c(kspace):
    # Step 1: Shift
    kspace_shifted = np.fft.ifftshift(kspace, axes=SPATIAL)
    # Step 2: Inverse Fourier transform
    image = np.fft.ifft2(kspace_shifted, axes=SPATIAL, norm="ortho")
    # Step 3: Shift back
    centered_image = np.fft.fftshift(image, axes=SPATIAL)
    return centered_image
