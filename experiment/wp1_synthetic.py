"""Deterministic CPU check. Run from the repository root with -m."""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from simulation.complex_signal import apply_linear_phase
from simulation.fft import fft2c, ifft2c
from simulation.phantom import elliptical_phantom, multi_tissue_phantom
from simulation.sampling import pe_mask
from simulation.sense import adjoint, cg_sense, coil_maps, forward, rss


def nrmse(result, truth):
    return float(np.linalg.norm(result - truth) / np.linalg.norm(truth))


def check_full():
    x = apply_linear_phase(elliptical_phantom(32, 9, 13))
    maps = coil_maps(x.shape)
    mask = pe_mask(32, stride=1, acs=0)
    estimate, stats = cg_sense(forward(x, maps, mask), maps, mask, lam=0, rtol=1e-12)
    stats.update(shape=list(maps.shape), lines=int(mask.sum()), complex_nrmse=nrmse(estimate, x))
    if stats["info"] or not (stats["complex_nrmse"] < 1e-10 and stats["rel_residual"] < 1e-10):
        raise RuntimeError(stats)
    return stats


def run():
    full = check_full()
    x = apply_linear_phase(multi_tissue_phantom(128))
    maps = coil_maps(x.shape)
    mask = pe_mask(128, stride=4, acs=16)
    y = forward(x, maps, mask)
    rng = np.random.default_rng(42)
    z = rng.normal(size=y.shape) + 1j * rng.normal(size=y.shape)
    left, right = np.vdot(y, z), np.vdot(x, adjoint(z, maps, mask))
    adj_err = float(abs(left - right) / max(abs(left), abs(right)))
    fft_err = nrmse(ifft2c(fft2c(z)), z)
    if not (adj_err < 1e-10 and fft_err < 1e-10 and mask.sum() == 44 and mask[56:72].all()):
        raise RuntimeError((adj_err, fft_err, mask.sum()))

    zf = rss(ifft2c(y))
    estimate, under = cg_sense(y, maps, mask, lam=1e-4)
    if under["info"] or not under["rel_residual"] < 1e-8:
        raise RuntimeError(under)
    ref, recon = np.abs(x), rss(maps * estimate)
    under.update(shape=list(y.shape), lines=int(mask.sum()), acs=16, stride=4,
                 effective_R=float(mask.size / mask.sum()), zf_nrmse=nrmse(zf, ref),
                 cg_nrmse=nrmse(recon, ref), complex_nrmse=nrmse(estimate, x))
    if not (0 <= under["cg_nrmse"] < under["zf_nrmse"] < 1):
        raise RuntimeError("Unexpected magnitude error on the known-map phantom")
    report = dict(fft_rel_l2=fft_err, adjoint_rel=adj_err, full=full, undersampled=under)
    return report, (ref, np.broadcast_to(mask, x.shape), zf, recon)


def plot(path, stats, ref, mask, zf, recon):
    fig = Figure(figsize=(11, 8), facecolor="#f5f7fa")
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(top=.84, bottom=.11, left=.04, right=.96, wspace=.10, hspace=.28)
    fig.text(.055, .94, "Multi-coil SENSE  /  Synthetic phantom", size=20, weight="bold")
    fig.text(.055, .896, f"8 coils    ·    128 × 128    ·    44 PE lines incl. 16 ACS    ·    "
             f"R = {stats['effective_R']:.2f}    ·    shared magnitude range [0, 1]", size=12)
    images = [ref, zf, recon, mask, abs(zf - ref), abs(recon - ref)]
    labels = ["Phantom magnitude", "Zero-filled RSS", "CG-SENSE RSS", "PE mask",
              f"Absolute error   ·   NRMSE {stats['zf_nrmse']:.2%}",
              f"Absolute error   ·   NRMSE {stats['cg_nrmse']:.2%}"]
    for i, (ax, data, label) in enumerate(zip(axes.flat, images, labels)):
        im = ax.imshow(data, cmap="magma" if i >= 4 else "gray", interpolation="nearest",
                       vmin=0, vmax=.5 if i >= 4 else 1)
        ax.set_title(label, fontsize=11, weight="bold")
        ax.set_axis_off()
    fig.colorbar(im, cax=fig.add_axes([.945, .11, .012, .32]))
    fig.text(.055, .04, f"λ = {stats['lam']:.0e}    ·    {stats['iterations']} CG iterations"
             f"    ·    relative normal-equation residual {stats['rel_residual']:.2e}", size=11)
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs") / "synthetic",
                        help="Write sense.png and metrics.json here (default: outputs/synthetic)")
    out = parser.parse_args().out
    report, images = run()
    out.mkdir(parents=True, exist_ok=True)
    plot(out / "sense.png", report["undersampled"], *images)
    summary = json.dumps(report, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(summary, encoding="utf-8")
    print(summary, out.resolve(), sep="\n")
