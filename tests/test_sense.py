import numpy as np
import pytest

from experiment.wp1_synthetic import check_full
from simulation.fft import fft2c, ifft2c
from simulation.sampling import pe_mask
from simulation.sense import adjoint, cg_sense, coil_maps, forward, rss


def test_fft_and_adjoint_on_odd_rectangular_grid():
    rng = np.random.default_rng(2026)
    maps = coil_maps((15, 21), 5)
    mask = pe_mask(21, 3, 5)
    x = rng.normal(size=(15, 21)) + 1j * rng.normal(size=(15, 21))
    z = rng.normal(size=maps.shape) + 1j * rng.normal(size=maps.shape)
    np.testing.assert_allclose(rss(maps), 1, atol=1e-13, rtol=0)
    np.testing.assert_allclose(ifft2c(fft2c(z)), z, atol=1e-13, rtol=0)
    np.testing.assert_allclose(fft2c(z), np.stack([fft2c(c) for c in z]), atol=1e-13)
    y = forward(x, maps, mask)
    assert not y[..., ~mask].any()
    np.testing.assert_allclose(np.vdot(y, z), np.vdot(x, adjoint(z, maps, mask)), rtol=1e-12)


def test_lines_include_acs_once():
    mask = pe_mask(128, 4, 16)
    assert mask.sum() == 32 + 16 - 4
    assert mask[56:72].all() and not mask[[55, 72]].any()
    with pytest.raises(ValueError):
        pe_mask(12, 4, 13)


def test_full_and_regularized_solve():
    assert check_full()["iterations"] == 1
    maps = coil_maps((9, 13))
    mask = np.ones(13, dtype=bool)
    x = np.full((9, 13), 1 + 2j)
    estimate, stats = cg_sense(forward(x, maps, mask), maps, mask, lam=.25)
    np.testing.assert_allclose(estimate, x / 1.25, rtol=1e-12)
    assert stats["info"] == 0 and stats["rel_residual"] < 1e-12


def test_undersampled_normal_equation():
    maps = coil_maps((19, 32))
    mask = pe_mask(32, 3, 8)
    x = np.zeros((19, 32), complex)
    x[3:12, 6:19] = .5 + .5j
    y = forward(x, maps, mask)
    estimate, stats = cg_sense(y, maps, mask, lam=1e-3)
    assert stats["info"] == 0 and stats["rel_residual"] < 1e-8
    assert np.linalg.norm(estimate - x) < np.linalg.norm(rss(ifft2c(y)) - abs(x))
