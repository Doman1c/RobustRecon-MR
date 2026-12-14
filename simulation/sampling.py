import numpy as np


def central_mask(shape, center_size=32):
    """Square low-pass window for illustration. SENSE uses pe_mask."""
    h, w = shape
    if center_size <= 0 or center_size > min(h, w):
        raise ValueError("Invalid center_size")
    mask = np.zeros(shape)

    start_h = h // 2 - center_size // 2
    end_h = start_h + center_size
    start_w = w // 2 - center_size // 2
    end_w = start_w + center_size

    mask[start_h:end_h, start_w:end_w] = 1
    return mask


def pe_mask(width, stride=4, acs=16):
    """Boolean PE vector. Count the union of periodic lines and central ACS."""
    if not 0 <= acs <= width or width < 1 or stride < 1:
        raise ValueError("Invalid PE width, ACS size or stride")
    mask = (np.arange(width) - width // 2) % stride == stride // 2
    start = width // 2 - acs // 2
    mask[start:start + acs] = True
    return mask
