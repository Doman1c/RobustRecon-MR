"""Single-slice SENSE on the original Cartesian grid, with a binary PE mask."""
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from .fft import fft2c, ifft2c


def rss(coils):
    return np.sqrt(np.sum(np.abs(coils) ** 2, axis=0))


def coil_maps(shape, ncoils=8):
    """Smooth complex fields on a ring, with sum_c |S_c|^2 = 1 per pixel."""
    y, x = np.meshgrid(*(np.linspace(-1, 1, n) for n in shape), indexing="ij")
    theta = np.arange(ncoils)[:, None, None] * (2 * np.pi / ncoils)
    u, v = np.cos(theta), np.sin(theta)
    distance2 = (x - 1.2 * u)**2 + (y - 1.2 * v)**2
    maps = np.exp(-1.4 * distance2 + 1j * (theta + 2 * (x * v - y * u)))
    return maps / rss(maps)


def forward(image, maps, mask):
    return mask * fft2c(maps * image)


def adjoint(data, maps, mask):
    return np.sum(maps.conj() * ifft2c(mask * data), axis=0)


def cg_sense(data, maps, mask, lam, rtol=1e-9, maxiter=300):
    """Solve (A^H A + lam I)x = A^H y. Report the recomputed relative residual."""
    if lam < 0 or mask.dtype != bool or mask.shape != (maps.shape[-1],):
        raise ValueError("Expected nonnegative lambda and a boolean PE vector")
    b = adjoint(data, maps, mask)

    def normal(vector):
        y = forward(vector.reshape(b.shape), maps, mask)
        return adjoint(y, maps, mask).ravel() + lam * vector

    iterations = 0

    def count(_):
        nonlocal iterations
        iterations += 1

    op = LinearOperator((b.size, b.size), matvec=normal, dtype=b.dtype)
    x, info = cg(op, b.ravel(), rtol=rtol, atol=0, maxiter=maxiter, callback=count)
    residual = np.linalg.norm(normal(x) - b.ravel()) / (np.linalg.norm(b) or 1)
    return x.reshape(b.shape), dict(lam=lam, rtol=rtol, maxiter=maxiter,
                                    iterations=iterations, info=info, rel_residual=float(residual))
