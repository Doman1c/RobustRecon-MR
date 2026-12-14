"""Exploratory R2/ACS24 support experiment. Only the final eigenvalue cutoff varies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import sigpy.mri as mr

from experiment.wp0_dev import new_dir, sha, write_json
from experiment.wp0_slice import audit, crop
from experiment.wp2_pair import (CAL, LAM, LIMIT, RTOL, digest, isolate, nrmse,
                                 read, require, table)
from experiment.wp2_r4 import foreground, measure
from simulation.fft import ifft2c
from simulation.sense import adjoint, forward, rss

CASES = ("D01", "D03", "D05", "D07")
CUTS = (.95, .90)


def split_maps(loose, eig):
    """SigPy's crop is applied after phase normalization. The 0.90 output contains
    every unmasked coefficient needed for both conditions."""
    require(np.isfinite(loose).all() and np.isfinite(eig).all(), "Nonfinite calibration")
    require(eig.shape == loose.shape[1:], "Eigenvalue field has wrong shape")
    strict = loose.copy(order="K")
    strict *= eig > .95
    for maps, cut in zip((strict, loose), CUTS):
        norm = rss(maps)
        active = norm > 0
        require(active.any() and np.array_equal(active, eig > cut), "Inconsistent cutoff support")
        require(np.max(abs(norm[active]-1)) < 1e-5, "Invalid map normalization")
    require(not np.any((rss(strict)>0) & (rss(loose)==0)), "Unexpected support loss")
    return strict, loose


def reconstruct(y, mask, maps, ref):
    b = adjoint(y, maps, mask)
    norm = float(np.linalg.norm(b))
    require(norm > 0 and np.isfinite(norm), "Bad right-hand side")
    start = perf_counter()
    app = mr.app.SenseRecon(y, maps, weights=mask.astype(np.float32), lamda=LAM,
                            solver="ConjugateGradient", tol=RTOL*norm,
                            max_iter=LIMIT, show_pbar=False)
    x = app.run()
    seconds = perf_counter()-start
    require(np.array_equal(y, app.y), "Solver input mismatch")
    predicted = forward(x, maps, mask)
    measurement = float(np.linalg.norm(predicted-y)/np.linalg.norm(y))
    residual = adjoint(predicted, maps, mask) + LAM*x - b
    rel = float(np.linalg.norm(residual)/norm)
    stop = ("nonpositive curvature" if app.alg.not_positive_definite else
            "relative tolerance" if app.alg.resid <= app.alg.tol else "iteration limit")
    image = crop(rss(maps*x), ref.shape).copy()
    active = rss(maps)>0
    roi = crop(active, ref.shape).copy()
    require(roi.any() and not image[~roi].any(), "Support inconsistent with output")
    log = dict(seconds=seconds, iterations=app.alg.iter, stop=stop, rel_residual=rel,
               measurement_residual=measurement, nrmse=nrmse(image,ref),
               support_pixels=int(active.sum()), crop_support_fraction=float(roi.mean()),
               active_sha=digest(roi), y_sha=digest(y), mask_sha=digest(mask), ref_sha=digest(ref),
               converged=stop=="relative tolerance" and rel <= RTOL)
    return image, roi, log


def baseline(key, src, cond, indices, meta, r2, r4, out):
    print(key, "calibration and 0.95", flush=True)
    old = read(r2/f"{key}_24.json")
    path = Path(src["path"])
    require(sha(path) == src["sha256"] and old["ok"], "Prior input unavailable")
    with h5py.File(path, "r") as f:
        a, _, k = audit(f, meta["index"])
        ref = f["reconstruction_rss"][meta["index"]]
    require(a.get("mode") == "retrospective" and a["crop_ro_pe"] == meta["crop"]
            and len(k) == meta["coils"], "Audit or crop mismatch")
    y, mask = measure(k, 2, cond, indices)
    ref.setflags(write=False)
    fg, threshold = foreground(ref)
    zf = crop(rss(ifft2c(y)),ref.shape).copy()
    for tag, val in (("ref",ref),("y",y),("mask",mask),("zf",zf)):
        require(digest(val) == meta[tag+"_sha"] == old[tag+"_sha"], tag+" hash mismatch")
    require(digest(fg) == read(r4/f"{key}_input.json")["foreground_sha"], "Foreground changed")
    calib, block_sha = isolate(y,24)
    require(block_sha == old["block_sha"], "ACS mismatch")
    settings = dict(CAL, calib_width=24, crop=.90, output_eigenvalue=True, show_pbar=False)
    t = perf_counter()
    loose, eig = mr.app.EspiritCalib(calib, **settings).run()
    calibration_s = perf_counter()-t
    # SigPy 0.1.27 keeps a singleton channel for broadcasting over coils.
    if eig.shape == (1, *loose.shape[1:]):
        eig = eig[0]
    strict, loose = split_maps(loose,eig)
    image, support, log = reconstruct(y,mask,strict,ref)
    prior_image = r2/f"{key}_cg24.npy" if key in ("D01","D03") else r4/f"{key}_r2cg24.npy"
    original = np.load(prior_image,allow_pickle=False)
    log.update(image_relative_difference=nrmse(image,original), image_identical=np.array_equal(image,original),
               nrmse_abs_difference=abs(log["nrmse"]-old["nrmse"]),
               residual_difference=abs(log["rel_residual"]-old["rel_residual"]))
    check = (log["converged"] and log["image_relative_difference"] < 1e-6
             and log["nrmse_abs_difference"] < 1e-6 and log["residual_difference"] < 1e-7
             and all(log[k] == old[k] for k in ("support_pixels","crop_support_fraction","iterations","stop"))
             and np.array_equal(support,np.load(r4/f"{key}_support24.npy")))
    log["reproduced"] = check
    write_json(out/f"{key}_95.json", log)
    require(check, key+" baseline did not reproduce")
    write_json(out/f"{key}_input.json", dict(**meta, block_sha=block_sha, calib_ro_pe=old["block_ro_pe"],
               calibration_s=calibration_s, foreground_threshold=threshold, fg_sha=digest(fg),
               eig_sha=digest(eig), shared_maps_sha=digest(loose)))
    np.savez(out/f"{key}_base.npz", ref=ref, fg=fg, zf=zf, cg95=image, active95=support,
             eigenvalue=crop(eig,ref.shape))
    loose.setflags(write=False)
    print(key, "0.95 reproduced", log["image_relative_difference"], flush=True)
    return y, mask, loose, ref


def relaxed(key, inputs, out):
    y, mask, maps, ref = inputs
    meta = read(out/f"{key}_input.json")
    require(digest(maps) == meta["shared_maps_sha"], "Shared maps changed")
    image, support, log = reconstruct(y,mask,maps,ref)
    require(all(log[t] == meta[t] for t in ("mask_sha","y_sha","ref_sha")), "Input changed")
    write_json(out/f"{key}_90.json", log)
    np.savez(out/f"{key}_relaxed.npz", cg90=image, active90=support)
    print(key, "0.90", log["stop"], log["rel_residual"], flush=True)


def main(dev,selection,r2,r4,out):
    cfg = read(r2/"config.json")
    require((cfg["calibration"],cfg["lam"],cfg["rtol"],cfg["max_iter"]) == (CAL,LAM,RTOL,LIMIT)
            and all(version(p)==v for p,v in cfg["versions"].items()), "Changed configuration")
    for path in (selection,dev/"manifest.csv",dev/"conditions.csv",dev/"pe_indices.json"):
        require(sha(path) == cfg["frozen"][path.name], "Frozen file changed")
    sources = {s["id"]:s for s in read(selection)["volumes"]}
    records = {r["id"]:r for r in table(dev/"manifest.csv")}
    conditions = {r["id"]:r for r in table(dev/"conditions.csv") if r["target_R"]=="2"}
    frozen, prior = read(dev/"pe_indices.json"), read(r2/"measurements.json")
    for key in CASES:
        row = records[key]
        require(row["use"]=="development_only" and int(row["index"])==prior[key]["index"],
                "Not a fixed development slice")
    out = new_dir(out)
    write_json(out/"config.json",dict(cases=CASES, selection="exploratory, post hoc development subset",
        R=2, block=[24,24], cuts=CUTS, calibration={k:v for k,v in CAL.items() if k!="crop"},
        shared="SigPy crop=.90 output with output_eigenvalue=True; strict = loose * (eig > .95)",
        lam=LAM,rtol=RTOL,max_iter=LIMIT,versions=cfg["versions"],threads=2,runner_sha=sha(Path(__file__)),
        foreground="reference >= 0.20 * percentile(reference,99.9)", frozen=cfg["frozen"],
        prior_reports=[sha(d/"report.md") for d in (r2,r4)]))
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {key:pool.submit(baseline,key,sources[key],conditions[key],frozen[key+"_R2"],
                                prior[key],r2,r4,out) for key in CASES}
        shared = {key:job.result() for key,job in jobs.items()}
        print("All four originals verified",flush=True)
        for job in [pool.submit(relaxed,key,shared[key],out) for key in CASES]:
            job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("dev","selection","r2","r4","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    main(**vars(parser.parse_args()))
