"""Frozen R=4 and targeted R=2 image recovery, without changing the original run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import sigpy.mri as mr

from experiment import wp2_pair as old
from experiment.wp0_dev import budget_mask, new_dir, sha, write_json
from experiment.wp0_slice import audit, center_run, crop
from experiment.wp2_pair import (CAL, IDS, LAM, LIMIT, RTOL, digest, isolate, nrmse,
                                 read, require, table)
from simulation.fft import ifft2c
from simulation.sense import adjoint, forward, rss

FOCUS = ("D03", "D05", "D07")
RULE = ("前景为同层中心裁剪的 HDF5 reconstruction_rss ≥ 0.20 × 该参考第 99.9 百分位。"
        "背景为补集，无形态学处理。仅作描述，不是组织分割。"
        "主指标为全裁剪区原始幅度 NRMSE。区域 NRMSE 使用该区域参考范数。"
        "归因比较使用各区域 CG24 与 ZF 的平方误差之差，除以全裁剪区参考能量。")


def foreground(ref):
    threshold = .20 * float(np.percentile(ref.astype(np.float64), 99.9))
    fg = ref.astype(np.float64) >= threshold
    require(fg.any() and not fg.all(), "Empty foreground or background")
    return fg, threshold


def measure(k, r, cond, frozen):
    support = np.any(k != 0, axis=(0, 1))
    mask = budget_mask(support, r)
    indices = np.flatnonzero(mask).tolist()
    lo, hi = center_run(mask)
    require(indices == frozen and int(support.sum()) == int(cond["native_pe"]) == r*len(indices)
            and len(indices) == int(cond["sampled"]) and hi-lo == int(cond["acs"]) == 24
            and [lo, hi] == [int(cond["center_start"]), int(cond["center_stop"])], "Mask mismatch")
    y = k * mask
    require(np.array_equal(y[..., mask], k[..., mask]) and not y[..., ~mask].any(), "Bad y")
    mask.setflags(write=False)
    y.setflags(write=False)
    return y, mask


def solve(y, mask, maps, shape, log):
    """Same initial value, normal equation, solver and independent check as wp2_pair."""
    b = adjoint(y, maps, mask)
    scale = float(np.linalg.norm(b))
    require(np.isfinite(scale) and scale > 0, "Bad right-hand side")
    t = perf_counter()
    try:
        app = mr.app.SenseRecon(y, maps, weights=mask.astype(np.float32), lamda=LAM,
                                solver="ConjugateGradient", tol=RTOL*scale,
                                max_iter=LIMIT, show_pbar=False)
        x = app.run()
    finally:
        log["solve_s"] = perf_counter()-t
    stop = ("nonpositive curvature" if app.alg.not_positive_definite else
            "relative tolerance" if app.alg.resid <= app.alg.tol else "iteration limit")
    log.update(stop=stop, iterations=app.alg.iter, solver_input_equal=bool(np.array_equal(app.y, y)))
    require(log["solver_input_equal"], "Solver measurement mismatch")
    residual = adjoint(forward(x, maps, mask), maps, mask) + LAM*x - b
    rel = float(np.linalg.norm(residual)/scale)
    log["rel_residual"] = rel if np.isfinite(rel) else None
    return crop(rss(maps*x), shape).copy()


def volume(key, src, row, conditions, frozen, r2, prior, out):
    print(key, "start", flush=True)
    path, i = Path(src["path"]), int(row["index"])
    require(row["use"] == "development_only" and row["eligible"] == "True"
            and sha(path) == src["sha256"] and i == prior["index"], "Frozen volume mismatch")
    with h5py.File(path, "r") as f:
        a, _, k = audit(f, i)
        ref = f["reconstruction_rss"][i]
    require(a.get("mode") == "retrospective" and a["reference_checked"] and
            a["crop_ro_pe"] == prior["crop"] and digest(ref) == prior["ref_sha"]
            and len(k) == prior["coils"], "Reference mismatch")
    ref.setflags(write=False)
    fg, threshold = foreground(ref)
    pairs = {r: measure(k, r, conditions[key, r], frozen[f"{key}_R{r}"]) for r in (2, 4)}
    y2, mask2 = pairs[2]
    y, mask = pairs[4]
    require(digest(y2) == prior["y_sha"] and digest(mask2) == prior["mask_sha"], "R2 input changed")
    zf = crop(rss(ifft2c(y)), ref.shape).copy()
    zf.setflags(write=False)
    inputs = dict(y_sha=digest(y), mask_sha=digest(mask), ref_sha=digest(ref), zf_sha=digest(zf))
    meta = dict(id=key, index=i, coils=len(k), native_pe=prior["native_pe"], R=4,
                sampled=int(mask.sum()), acs=24, center=center_run(mask), crop=a["crop_ro_pe"],
                pe_indices=np.flatnonzero(mask).tolist(), zf_nrmse=nrmse(zf, ref),
                threshold=threshold, foreground_sha=digest(fg), **inputs)
    write_json(out/f"{key}_input.json", meta)
    arrays = dict(ref=ref, fg=fg, zf4=zf)
    if key in FOCUS:
        if key == "D03":
            with np.load(r2/f"{key}_shared.npz") as stored:
                arrays["zf2"] = stored["zf"]
        else:
            arrays["zf2"] = crop(rss(ifft2c(y2)), ref.shape).copy()
        require(digest(arrays["zf2"]) == prior["zf_sha"], "R2 ZF changed")
    np.savez(out/f"{key}_input.npz", **arrays)
    for width in (24, 16):
        previous = read(r2/f"{key}_{width}.json")
        log = dict(id=key, block=width, ok=False, stage="calibration", **inputs)
        try:
            require(all(previous[t] == prior[t] for t in inputs), "Original run input mismatch")
            calib, block_sha = isolate(y, width)
            bounds = [[n//2-width//2, n//2+width//2] for n in k.shape[-2:]]
            log.update(block_sha=block_sha, block_ro_pe=bounds, retained_center_outside_block=24-width)
            require(block_sha == previous["block_sha"] == digest(crop(y2, (width, width)))
                    and bounds == previous["block_ro_pe"], "Calibration data changed")
            start = perf_counter()
            try:
                maps = mr.app.EspiritCalib(calib, calib_width=width, **CAL, show_pbar=False).run()
            finally:
                log["calibration_s"] = perf_counter()-start
            norm = rss(maps)
            active = norm > 0
            support = crop(active, ref.shape).copy()
            log.update(finite_maps=bool(np.isfinite(maps).all()), support_pixels=int(active.sum()),
                       crop_support_fraction=float(support.mean()), support_sha=digest(support))
            require(log["finite_maps"] and support.any() and maps.shape == k.shape, "Bad maps")
            log["map_norm_max_error"] = float(np.max(abs(norm[active]-1)))
            require(log["map_norm_max_error"] < 1e-5, "Map norm error")
            require(log["support_pixels"] == previous["support_pixels"] and
                    log["crop_support_fraction"] == previous["crop_support_fraction"], "R2 support count changed")
            np.save(out/f"{key}_support{width}.npy", support)
            log["stage"] = "CG"
            image = solve(y, mask, maps, ref.shape, log)
            np.save(out/f"{key}_cg{width}.npy", image)
            require(digest(y) == inputs["y_sha"] and digest(mask) == inputs["mask_sha"]
                    and digest(ref) == inputs["ref_sha"] and digest(zf) == inputs["zf_sha"],
                    "Input changed during reconstruction")
            log["nrmse"] = nrmse(image, ref)
            require(log["stop"] == "relative tolerance" and log["rel_residual"] is not None
                    and log["rel_residual"] <= RTOL, "Convergence check failed")
            log.update(ok=True, stage="evaluated")
        except Exception as exc:
            log["reason"] = f"{type(exc).__name__}: {exc}"
        write_json(out/f"{key}_{width}.json", log)
        print(key, width, log.get("reason", "passed"), log.get("rel_residual"), flush=True)
        if key in FOCUS and "support_sha" in log and (out/f"{key}_support{width}.npy").exists():
            recovery = dict(source="original" if key == "D03" else "replay", ok=False)
            try:
                if key == "D03":
                    recovered = np.load(r2/f"{key}_cg{width}.npy")
                else:
                    recovered = solve(y2, mask2, maps, ref.shape, recovery)
                    require(recovery["stop"] == previous["stop"] and recovery["rel_residual"] <= RTOL,
                            "R2 replay did not converge")
                diff = abs(nrmse(recovered, ref)-previous["nrmse"])
                require(diff < 1e-6 and not recovered[~support].any(), "R2 replay mismatch")
                np.save(out/f"{key}_r2cg{width}.npy", recovered)
                recovery.update(ok=True, nrmse_abs_difference=diff)
            except Exception as exc:
                recovery["reason"] = str(exc)
            write_json(out/f"{key}_replay{width}.json", recovery)


def main(dev, selection, r2, out):
    cfg = read(r2/"config.json")
    require((cfg["calibration"], cfg["lam"], cfg["rtol"], cfg["max_iter"]) ==
            (CAL, LAM, RTOL, LIMIT) and all(version(p) == v for p,v in cfg["versions"].items()),
            "Prior configuration changed")
    for p in (selection, dev/"manifest.csv", dev/"conditions.csv", dev/"pe_indices.json", Path(old.__file__)):
        require(sha(p) == cfg["frozen"][p.name], "Frozen dependency changed")
    out = new_dir(out)
    (out/"foreground_rule.txt").write_text(RULE, encoding="utf-8")
    cfg.update(target_R=4, examples=list(FOCUS), foreground_rule=RULE, runner_sha=sha(Path(__file__)),
               prior_files={p.name:sha(p) for p in r2.iterdir() if p.is_file()})
    write_json(out/"config.json", cfg)
    prior = read(r2/"measurements.json")
    sources = read(selection)["volumes"]
    rows = table(dev/"manifest.csv")
    frozen = read(dev/"pe_indices.json")
    cond = {(r["id"], int(r["target_R"])):r for r in table(dev/"conditions.csv")}
    require(all(tuple(r["id"] for r in group)==IDS for group in (sources, rows)), "ID mismatch")
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {key:pool.submit(volume,key,src,row,cond,frozen,r2,prior[key],out)
                for key,src,row in zip(IDS,sources,rows)}
        for key, job in jobs.items():
            try:
                job.result()
            except Exception as exc:
                write_json(out/f"{key}_failure.json", dict(id=key, reason=str(exc)))
                print(key, str(exc), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("dev", "selection", "r2", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    main(**vars(parser.parse_args()))
