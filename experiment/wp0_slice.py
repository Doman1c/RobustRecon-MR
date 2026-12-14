"""Read one fastMRI slice only. Keep the audit and every preview outside Git."""
import argparse
import hashlib
import json
import tarfile
import xml.etree.ElementTree as ET
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from simulation.fft import ifft2c
from simulation.sampling import pe_mask
from simulation.sense import adjoint, cg_sense, forward, rss

ACS = 24


def check_archive(archive, path):
    """Compare the first regular HDF5 member in place, including XZ-wrapped tar."""
    with tarfile.open(archive, "r:*") as tf:
        member = next(m for m in tf if m.isfile() and m.name.endswith((".h5", ".hdf5")))
        if Path(member.name).name != path.name or member.size != path.stat().st_size:
            raise ValueError("Local file does not match the first HDF5 member")
        with tf.extractfile(member) as stream, path.open("rb") as local:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != hashlib.file_digest(local, "sha256").hexdigest():
                raise ValueError("HDF5 SHA-256 mismatch")
        return dict(archive=archive.name, member=member.name, bytes=member.size, sha256=digest)


def center_run(lines):
    """Zero-based, half-open contiguous interval containing DC."""
    i = j = len(lines) // 2
    if lines[i]:
        while i and lines[i-1]:
            i -= 1
        while j < len(lines) and lines[j]:
            j += 1
    return [i, j]


def crop(a, shape):
    i, j = (n // 2 - m // 2 for n, m in zip(a.shape[-2:], shape))
    return a[..., i:i + shape[0], j:j + shape[1]]


def geometry(xml):
    root = ET.fromstring(xml)
    for node in root.iter():
        node.tag = node.tag.split("}")[-1]
    enc, = root.findall("encoding")
    limits = enc.find("encodingLimits/kspace_encoding_step_1")
    result = dict(trajectory=enc.findtext("trajectory"),
                  channels=int(root.findtext("acquisitionSystemInformation/receiverChannels")),
                  pe_limits=[int(limits.findtext(k)) for k in ("minimum", "center", "maximum")],
                  pe_factor=enc.findtext("parallelImaging/accelerationFactor/kspace_encoding_step_1"))
    for name in ("encodedSpace", "reconSpace"):
        size = [int(enc.findtext(f"{name}/matrixSize/{k}")) for k in "xy"]
        fov = [float(enc.findtext(f"{name}/fieldOfView_mm/{k}")) for k in "xy"]
        result[name] = dict(size=size, fov_mm=fov, pixel_mm=[f/n for f, n in zip(fov, size)])
    return result


def audit(f, index):
    keys = ("kspace", "mask", "ismrmrd_header", "reconstruction_rss")
    fields = {k: dict(shape=f[k].shape, dtype=str(f[k].dtype)) if k in f else None for k in keys}
    k = f["kspace"][index]
    c, h, w = k.shape
    if not np.iscomplexobj(k) or not np.isfinite(k).all():
        raise ValueError("Need finite complex multicoil k-space")
    lines = np.any(k != 0, axis=(0, 1))
    rows = np.any(k != 0, axis=(0, 2))
    report = dict(fields=fields, slice_index=index, coils=c, acquisition=str(f.attrs.get("acquisition")),
                  nonzero_columns=int(lines.sum()), zero_columns=np.flatnonzero(~lines).tolist(),
                  nonzero_rows=int(rows.sum()), pe_axis=None, reference_checked=False,
                  usage="single-slice development only", status="preview only")
    native = rss(ifft2c(k))
    try:
        g = report["geometry"] = geometry(f["ismrmrd_header"][()])
    except (KeyError, AttributeError, ET.ParseError, ValueError, TypeError, ZeroDivisionError):
        report["reason"] = "Unverified encoding header"
        return report, native, None

    if not (g["trajectory"] == "cartesian" and g["encodedSpace"]["size"] == [h, w]
            and h != w and c == g["channels"] and c > 1
            and g["pe_limits"] == [0, w // 2, w - 1]):
        report["reason"] = "Unverified axes, receiver count or PE limits"
        return report, native, None
    report["pe_axis"] = -1
    shape = g["reconSpace"]["size"]
    if not (all(0 < m <= n for m, n in zip(shape, (h, w)))
            and np.allclose(g["encodedSpace"]["pixel_mm"], g["reconSpace"]["pixel_mm"], rtol=1e-3)):
        report["reason"] = "Unsupported display crop"
        return report, native, None
    native = crop(native, shape)
    report["crop_ro_pe"] = [[n//2 - m//2, n//2 - m//2 + m] for n, m in zip((h, w), shape)]
    report["native_center_run"] = center_run(lines)
    stored = f["mask"][()] if "mask" in f else None
    mask_ok = stored is None or (stored.shape == (w,) and np.array_equal(stored, lines))
    center = crop(k, (ACS, ACS))
    acs_ok = center.shape == (c, ACS, ACS) and np.all(center != 0)
    report.update(central_block=ACS, acs_ok=bool(acs_ok),
                  mask_consistent=None if stored is None else bool(mask_ok))
    if not mask_ok:
        report["reason"] = "Stored PE mask disagrees with measured support or shape"
    elif not acs_ok:
        report["reason"] = "Incomplete central 24 x 24 calibration block"
    elif not np.all(np.any(k[:, :, lines] != 0, axis=0)):
        report["reason"] = "Missing readout samples within nonzero lines"
    elif not lines.all() and stored is None:
        report["reason"] = "Unexplained gaps without a stored PE mask"
    elif lines.all() and g["pe_factor"] != "1":
        report["reason"] = "Native PE acceleration not confirmed as one"
    if "reason" in report:
        return report, native, None

    report["mode"] = "native"
    if lines.all() and "reconstruction_rss" in f and f["reconstruction_rss"].shape == (len(f["kspace"]), *shape):
        ref = f["reconstruction_rss"][index]
        if np.isfinite(ref).all() and np.all(ref >= 0) and np.linalg.norm(ref) > 0:
            diff = float(np.linalg.norm(native - ref) / np.linalg.norm(ref))
            report.update(rss_rel_difference=diff, reference_checked=diff < 1e-5)
            if report["reference_checked"]:
                report["mode"] = "retrospective"
    return report, native, k


def measurement(k, mode):
    mask = np.any(k != 0, axis=(0, 1))
    if mode == "retrospective":
        if not mask.all():
            raise ValueError("Retrospective sampling requires verified full support")
        mask = pe_mask(k.shape[-1], stride=2, acs=ACS)
    y = k * mask if mode == "retrospective" else k
    if not np.array_equal(crop(y, (ACS, ACS)), crop(k, (ACS, ACS))):
        raise ValueError("Calibration region changed")
    y.setflags(write=False)
    mask.setflags(write=False)
    return y, mask


def sense(y, mask):
    import sigpy.mri as mr

    calibration = dict(calib_width=ACS, kernel_width=6, thresh=.02, crop=.95, max_iter=50)
    start = perf_counter()
    # Isolate the allowed square explicitly, even if the input has more central lines.
    calib = np.zeros_like(y)
    crop(calib, (ACS, ACS))[:] = crop(y, (ACS, ACS))
    maps = mr.app.EspiritCalib(calib, **calibration, show_pbar=False).run()
    calib_s = perf_counter() - start
    if not np.isfinite(maps).all() or not np.any(maps):
        raise ValueError("Invalid calibration")
    lam, rtol, limit = .01, 1e-5, 80
    b = adjoint(y, maps, mask)
    scale = float(np.linalg.norm(b))
    if not scale > 0:
        raise ValueError("Empty right-hand side")
    start = perf_counter()
    app = mr.app.SenseRecon(y, maps, weights=mask.astype(np.float32), lamda=lam,
                            solver="ConjugateGradient", tol=rtol * scale,
                            max_iter=limit, show_pbar=False)
    x = app.run()
    solve_s = perf_counter() - start
    # Independent NumPy check, including lambda and the actual retained PE lines.
    residual = adjoint(forward(x, maps, mask), maps, mask) + lam * x - b
    rel = float(np.linalg.norm(residual) / scale)
    stop = ("nonpositive curvature" if app.alg.not_positive_definite else
            "relative tolerance" if app.alg.resid <= app.alg.tol else "iteration limit")
    stats = dict(sigpy=version("sigpy"), device="cpu", calibration=calibration,
                 calibration_s=calib_s, sense_s=solve_s, iterations=app.alg.iter, lam=lam,
                 maxiter=limit, rtol=rtol, rel_residual=rel,
                 stop=stop, converged=rel <= rtol and stop == "relative tolerance")
    start = perf_counter()
    other, check = cg_sense(y, maps, mask, lam, rtol, limit)
    check.update(seconds=perf_counter()-start, implementation="NumPy operators + SciPy cg",
                 complex_relative_difference=float(np.linalg.norm(other-x)/np.linalg.norm(x)))
    stats["independent_check"] = check
    return rss(maps * x), stats


def preview(path, panels, vmax, heading):
    """Render one pixel per sample, then reopen the PNG and check each panel."""
    h, w = panels[0][1].shape
    width, height = (w + 24) * len(panels), h + 104
    fig = Figure(figsize=(width/100, height/100), dpi=100, facecolor="#f4f7fa")
    fig.text(.5, 1-26/height, heading, ha="center", va="center", size=11, weight="bold")
    for i, (title, data) in enumerate(panels):
        if data.shape != (h, w) or not np.isfinite(data).all() or data.max() <= 0:
            raise ValueError("Empty, non-finite or mismatched panel")
        left = 12 + i * (w + 24)
        ax = fig.add_axes([left/width, 16/height, w/width, h/height])
        ax.imshow(data, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest", origin="upper")
        ax.set_title(title, fontsize=11, pad=9)
        ax.set_axis_off()
    fig.savefig(path, dpi=100)
    with Image.open(path) as png:
        pixels = np.asarray(png.convert("L"))
        for i, (_, data) in enumerate(panels):
            left = 12 + i * (w + 24)
            actual = pixels[height-16-h:height-16, left:left+w]
            expected = np.clip(data/vmax, 0, 1) * 255
            if np.ptp(actual) == 0 or np.max(abs(actual - expected)) > 2:
                raise ValueError(f"PNG panel {i} failed window/orientation check")


def main(path, index, out, archive=None):
    if out.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Real results must stay outside the repository")
    provenance = check_archive(archive, path) if archive else None
    with h5py.File(path, "r") as f:
        if index is None:
            index = len(f["kspace"]) // 2
        report, native, k = audit(f, index)
        ref = f["reconstruction_rss"][index] if report["reference_checked"] else None
    out.mkdir(parents=True, exist_ok=False)
    vmax = float(np.percentile(native, 99.9)) or float(native.max())
    report.update(source=path.name, provenance=provenance, display_range=[0, vmax])
    heading = f"{report['acquisition']}   /   slice {index}   /   {report['coils']} coils"

    def save():
        text = json.dumps(report, indent=2, allow_nan=False)
        (out / "real_audit.json").write_text(text, encoding="utf-8")

    save()
    preview(out / "real_native.png", [("Native RSS", native)], vmax, heading)
    if k is None:
        print(report["reason"])
        return
    mode = report["mode"]
    y, mask = measurement(k, mode)
    h, w = y.shape[-2:]
    n = int(mask.sum())
    digest = hashlib.sha256(y.tobytes()).hexdigest()
    report.update(stride=2 if mode == "retrospective" else None, retained_lines=n,
                  effective_R=w/n, retained_center_run=center_run(mask), calibration_pe_lines=ACS,
                  calibration_ro_pe=[[d//2-ACS//2, d//2+ACS//2] for d in (h, w)],
                  pe_indices=np.flatnonzero(mask).tolist(), input_sha256=digest)
    heading += f"   /   {mode}   /   {n} of {w} PE   /   R = {w/n:.3f}"
    zf = crop(rss(ifft2c(y)), native.shape)
    preview(out / "real_zf.png", [("Zero-filled RSS", zf)], vmax, f"{mode}   /   R = {w/n:.3f}")
    save()
    recon, stats = sense(y, mask)
    cg = crop(recon, native.shape)
    if digest != hashlib.sha256(y.tobytes()).hexdigest():
        raise ValueError("Measurement changed during reconstruction")
    report.update(status="CG completed", cg=stats, same_input=True)
    save()
    panels = [("Zero-filled RSS", zf), ("CG-SENSE RSS", cg)]
    if ref is not None:
        errors = [float(np.linalg.norm(a-ref)/np.linalg.norm(ref)) for a in (zf, cg)]
        report.update(reference="HDF5 reconstruction_rss, same slice, unscaled",
                      magnitude_nrmse=dict(zf=errors[0], cg=errors[1]))
        panels = [("Stored RSS reference", ref)] + [
            (f"{t}   /   NRMSE {e:.2%}", a) for (t, a), e in zip(panels, errors)]
    preview(out / "real_comparison.png", panels, vmax, heading)
    report["png_check"] = "reopened, nonconstant, aligned, shared range within 2 gray levels"
    check = stats["independent_check"]
    ok = (stats["converged"] and check["info"] == 0 and check["rel_residual"] <= stats["rtol"]
          and check["complex_relative_difference"] < 1e-5)
    report["status"] = "verified" if ok else "review solver diagnostics"
    save()
    print(json.dumps({k: v for k, v in report.items() if k != "pe_indices"}, indent=2))
    if not ok:
        raise RuntimeError(report["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--index", type=int, help="Zero-based, defaults to N//2")
    parser.add_argument("--archive", type=Path, help="Check first HDF5 member without extracting")
    parser.add_argument("--out", type=Path, required=True, help="New local directory outside repo")
    args = parser.parse_args()
    main(args.file, args.index, args.out, args.archive)
