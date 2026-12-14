"""Frozen R=2 development measurements. Two SigPy square calibration blocks."""
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import sigpy as sp
import sigpy.mri as mr

from experiment.wp0_dev import budget_mask, new_dir, sha, write_json
from experiment.wp0_slice import audit, center_run, crop
from simulation.fft import ifft2c
from simulation.sense import adjoint, forward, rss

IDS = tuple(f"D{i:02}" for i in range(1, 9))
EXAMPLES = ("D01", "D03")
CAL = dict(kernel_width=6, thresh=.02, crop=.95, max_iter=50)
LAM, RTOL, LIMIT = .01, 1e-5, 80


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def nrmse(a, ref):
    require(a.shape == ref.shape and np.isfinite(a).all() and a.max() > 0, "Invalid RSS")
    return float(np.linalg.norm(a-ref) / np.linalg.norm(ref))


def prepare(dev, selection):
    require(sha(selection) == read(dev/"selection_record.json")["selection_sha256"], "Selection changed")
    sources = read(selection)["volumes"]
    records = table(dev/"manifest.csv")
    conditions = [r for r in table(dev/"conditions.csv") if r["target_R"] == "2"]
    for rows in (sources, records, conditions):
        require(tuple(r["id"] for r in rows) == IDS, "Expected exactly frozen D01-D08 in order")
    frozen = read(dev/"pe_indices.json")
    items = {}
    for src, row, cond in zip(sources, records, conditions):
        key, path = row["id"], Path(src["path"])
        require(row["use"] == "development_only" and row["eligible"] == "True", "Not development")
        require(sha(path) == src["sha256"], key+" volume changed")
        i = int(row["index"])
        with h5py.File(path, "r") as f:
            a, _, k = audit(f, i)
            ref = f["reconstruction_rss"][i]
        require(a.get("mode") == "retrospective" and a["reference_checked"] and
                a["crop_ro_pe"] == json.loads(row["crop"]) and a["acquisition"] == "AXT2" and
                k.shape == tuple(int(row[n]) for n in ("coils", "ro", "pe_grid")), key+" audit")
        support = np.any(k != 0, axis=(0, 1))
        mask = budget_mask(support, 2)
        indices = np.flatnonzero(mask).tolist()
        lines = len(indices)
        bounds = center_run(mask)
        require(indices == frozen[key+"_R2"] and lines == int(cond["sampled"]) and
                int(support.sum()) == int(cond["native_pe"]) == 2*lines and
                bounds == [int(cond["acs_start"]), int(cond["acs_stop"])] and
                bounds[1]-bounds[0] == int(cond["acs"]) == 24, key+" frozen mask")
        y = k * mask
        require(np.array_equal(y[..., mask], k[..., mask]) and not y[..., ~mask].any(), key+" measurement")
        for array in (mask, y, ref):
            array.setflags(write=False)
        zf = crop(rss(ifft2c(y)), ref.shape).copy()
        zf.setflags(write=False)
        meta = dict(id=key, index=i, coils=k.shape[0], native_pe=int(support.sum()), sampled=lines,
                    R=int(support.sum())/lines, acs=24, center=bounds, pe_indices=indices,
                    crop=a["crop_ro_pe"], reference_check=a["rss_rel_difference"],
                    mask_sha=digest(mask), y_sha=digest(y), ref_sha=digest(ref), zf_sha=digest(zf),
                    zf_nrmse=nrmse(zf, ref), display_max=float(np.percentile(ref, 99.9)))
        items[key] = meta, y, mask, ref, zf
    return items


def isolate(y, width):
    """Match SigPy's actual square resize; no data outside this block enters calibration."""
    block = crop(y, (width, width))
    calib = np.zeros_like(y)
    crop(calib, (width, width))[:] = block
    used = sp.resize(calib, [len(y), width, width])
    require(np.array_equal(used, block) and np.all(block != 0)
            and np.count_nonzero(calib) == block.size, "Unexpected calibration support")
    return calib, digest(used)


def solve(y, mask, shape, width, log):
    log.update(block=width, block_ro_pe=[[n//2-width//2, n//2+width//2] for n in y.shape[-2:]],
               retained_center_outside_block=24-width, stage="calibration")
    calib, log["block_sha"] = isolate(y, width)
    start = perf_counter()
    try:
        maps = mr.app.EspiritCalib(calib, calib_width=width, **CAL, show_pbar=False).run()
    finally:
        log["calibration_s"] = perf_counter()-start
    log["finite_maps"] = bool(np.isfinite(maps).all())
    require(log["finite_maps"] and maps.shape == y.shape, "Invalid single maps")
    norm = rss(maps)
    active = norm > 0
    roi = crop(active, shape)
    log.update(support_pixels=int(active.sum()), crop_support_fraction=float(roi.mean()))
    require(roi.any(), "Empty map support in evaluation crop")
    log["map_norm_max_error"] = float(np.max(abs(norm[active]-1)))
    require(log["map_norm_max_error"] < 1e-5, "Map norm mismatch")
    log["stage"] = "CG"
    b = adjoint(y, maps, mask)
    scale = float(np.linalg.norm(b))
    require(np.isfinite(scale) and scale > 0, "Invalid right-hand side")
    start = perf_counter()
    try:
        app = mr.app.SenseRecon(y, maps, weights=mask.astype(np.float32), lamda=LAM,
                                solver="ConjugateGradient", tol=RTOL*scale,
                                max_iter=LIMIT, show_pbar=False)
        x = app.run()
    finally:
        log["solve_s"] = perf_counter()-start
    stop = ("nonpositive curvature" if app.alg.not_positive_definite else
            "relative tolerance" if app.alg.resid <= app.alg.tol else "iteration limit")
    log.update(iterations=app.alg.iter, stop=stop, solver_input_equal=bool(np.array_equal(app.y, y)))
    require(log["solver_input_equal"], "SigPy input mismatch")
    residual = adjoint(forward(x, maps, mask), maps, mask) + LAM*x - b
    rel = float(np.linalg.norm(residual)/scale)
    require(np.isfinite(rel), "Nonfinite residual")
    log["rel_residual"] = rel
    require(stop == "relative tolerance" and rel <= RTOL, "Convergence check failed")
    return crop(rss(maps*x), shape).copy()


def run_one(out, item, width):
    meta, y, mask, ref, zf = item
    key = meta["id"]
    log = dict(id=key, ok=False, stage="measurement")
    print(key, width, "start", flush=True)
    try:
        for name, val in (("y", y), ("mask", mask), ("ref", ref), ("zf", zf)):
            log[name+"_sha"] = digest(val)
            require(log[name+"_sha"] == meta[name+"_sha"], name+" changed")
        recon = solve(y, mask, ref.shape, width, log)
        require(digest(y) == meta["y_sha"] and digest(mask) == meta["mask_sha"], "Measurement changed")
        log.update(nrmse=nrmse(recon, ref), stage="evaluated")
        if key in EXAMPLES:
            np.save(out/f"{key}_cg{width}.npy", recon, allow_pickle=False)
        log["ok"] = True
    except Exception as exc:
        log["reason"] = f"{type(exc).__name__}: {exc}"
    write_json(out/f"{key}_{width}.json", log)
    print(key, width, log.get("reason", "passed"), log.get("rel_residual"), flush=True)
    return log


def main(dev, selection, out):
    out = new_dir(out)
    inputs = prepare(dev, selection)
    write_json(out/"config.json", dict(target_R=2, acs=24, blocks=[24, 16], calibration=CAL,
               lam=LAM, rtol=RTOL, max_iter=LIMIT, solver="SigPy CPU ConjugateGradient",
               examples=EXAMPLES, threads=2, openblas=os.getenv("OPENBLAS_NUM_THREADS"),
               versions={p:version(p) for p in ("numpy", "sigpy", "scipy", "h5py")},
               frozen={p.name:sha(p) for p in (dev/"manifest.csv",dev/"conditions.csv",
                       dev/"pe_indices.json", selection, Path(__file__))}))
    write_json(out/"measurements.json", {key:item[0] for key,item in inputs.items()})
    for key in EXAMPLES:
        np.savez(out/f"{key}_shared.npz", ref=inputs[key][3], zf=inputs[key][4])
    with ThreadPoolExecutor(max_workers=2) as pool:
        for width in (24, 16):
            jobs = [pool.submit(run_one, out, item, width) for item in inputs.values()]
            reports = [job.result() for job in jobs]
            if width == 24:
                require(all(r["ok"] for r in reports), "Inspect baseline failures before ablation")
                print("All baseline checks passed", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("dev", "selection", "out"):
        ap.add_argument("--"+name, type=Path, required=True)
    args = ap.parse_args()
    main(args.dev, args.selection, args.out)
