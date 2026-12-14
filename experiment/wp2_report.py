"""Check the saved R=2 experiment against its source and report all eight rows."""
import argparse
import json
from pathlib import Path
from statistics import median

import h5py
import numpy as np

from experiment.wp0_dev import sha, write_csv, write_json
from experiment.wp0_slice import crop, preview
from experiment.wp2_pair import IDS, EXAMPLES, digest, nrmse, read, require, table


def check_pair(meta, runs, k, ref, indices):
    # Independent reconstruction of the input from the frozen indices, without a second ZF.
    c, h, w = k.shape
    mask = np.zeros(w, bool)
    mask[indices] = True
    y = np.zeros_like(k)
    y[..., mask] = k[..., mask]
    require(meta["pe_indices"] == indices and len(indices) == mask.sum() == w//2 and
            meta["sampled"] == w//2 and meta["R"] == 2 and c == meta["coils"] and
            mask[w//2-12:w//2+12].all() and not mask[[w//2-13, w//2+12]].any(), "Wrong R=2 mask")
    # Complex multiplication can leave -0 in excluded lines. Check scatter equality
    # numerically, then use the original multiplication for byte-exact provenance.
    encoded = k * mask
    require(np.array_equal(y, encoded), "Scatter and multiplication disagree")
    require(digest(encoded) == meta["y_sha"] and digest(mask) == meta["mask_sha"]
            and digest(ref) == meta["ref_sha"], "Source mismatch")
    for width, r in zip((24, 16), runs):
        require(all(meta[t] == r[t] for t in ("id", "mask_sha", "y_sha", "zf_sha", "ref_sha")),
                "Unmatched measurements or reference")
        bounds = [[d//2-width//2, d//2+width//2] for d in (h, w)]
        require(r["block_ro_pe"] == bounds and r["block"] == width and
                r["block_sha"] == digest(crop(y, (width, width))), "Calibration mismatch")
        if r["ok"]:
            require(r["solver_input_equal"] and r["finite_maps"] and r["crop_support_fraction"] > 0
                    and r["stop"] == "relative tolerance" and r["rel_residual"] <= 1e-5,
                    "Invalid success status")


def paired_row(meta, base, small):
    z = meta["zf_nrmse"]
    row = {k:v for k,v in meta.items() if k != "pe_indices"}
    for width, r in ((24, base), (16, small)):
        for name in ("ok", "reason", "block_ro_pe", "block_sha", "finite_maps",
                     "crop_support_fraction", "map_norm_max_error", "calibration_s", "solve_s",
                     "stop", "iterations", "rel_residual", "nrmse"):
            row[f"cal{width}_{name}"] = r.get(name)
        if r["ok"]:
            row[f"gain{width}_pp"] = 100*(z-r["nrmse"])
            row[f"relative_gain{width}_pct"] = 100*(z-r["nrmse"])/z if z else None
    row["delta_pp"] = 100*(small["nrmse"]-base["nrmse"]) if base["ok"] and small["ok"] else None
    return row


def summarize(rows, name):
    vals = [r[name] for r in rows if r.get(name) is not None]
    if not vals:
        return dict(count=0)
    return dict(count=len(vals), median=median(vals), minimum=min(vals), maximum=max(vals),
                positive=sum(x > 0 for x in vals), negative=sum(x < 0 for x in vals))


def figure(out, meta, runs):
    key = meta["id"]
    with np.load(out/f"{key}_shared.npz") as arrays:
        ref, zf = arrays["ref"], arrays["zf"]
    require(digest(ref) == meta["ref_sha"] and digest(zf) == meta["zf_sha"], "Example mismatch")
    require(abs(nrmse(zf, ref)-meta["zf_nrmse"]) < 1e-6, "Example ZF metric mismatch")
    panels = [("Stored RSS reference", ref), (f"Zero-filled RSS   {meta['zf_nrmse']:.2%}", zf)]
    failed = []
    checks = []
    for width, r in zip((24, 16), runs):
        if not r["ok"]:
            failed.append(f"  /  {width}x{width} failed")
            continue
        image = np.load(out/f"{key}_cg{width}.npy", allow_pickle=False)
        require(abs(nrmse(image, ref)-r["nrmse"]) < 1e-6, "Example CG metric mismatch")
        # For these examples the nonzero RSS set can be checked against the logged map support.
        error2 = (image.astype(np.float64)-ref)**2
        area = float(np.count_nonzero(image)/image.size)
        agreement = abs(area-r["crop_support_fraction"]) < 0.5/image.size
        if agreement and error2.sum() > 0:
            checks.append(dict(id=key, block=width, active_fraction=area,
                               zero_region_sse_fraction=float(error2[image == 0].sum()/error2.sum()),
                               amplitude_norm_ratio=float(np.linalg.norm(image)/np.linalg.norm(ref))))
        panels.append((f"CG-SENSE   {width}×{width}   {r['nrmse']:.2%}", image))
    heading = (f"{key}   /   slice {meta['index']}   /   {meta['coils']} coils   /   R = 2"
               f"   /   {meta['sampled']} PE lines incl. 24 ACS   /   shared window   /   NRMSE"
               + "".join(failed))
    preview(out/f"{key}.png", panels, meta["display_max"], heading)
    return checks


def report(out, rows, stats):
    lines = ["# R=2 开发切片配对结果", "",
             "每卷只用已登记的中间层。两组共享精确 R=2 的 Ω、24 条连续中心线、复测量和同层文件 RSS。"
             "SigPy 只接受正方形校准区，RO 和 PE 同时由 24 缩到 16。额外 8 条中心线仍参与 CG。", "",
             "## 幅度 NRMSE 与配对差", "",
             "改善 = 零填充 − CG24。校准变化 = CG16 − CG24，正数表示缩小校准块后误差增加。差值单位均为百分点。", "",
             "| 卷 | 索引 | 线圈 | PE 线 | 零填充 | CG24 | 改善 | CG16 | 校准变化 | 状态 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        small = f"{r['cal16_nrmse']:.3%}" if r["cal16_ok"] else "—"
        delta = f"{r['delta_pp']:+.3f}" if r["delta_pp"] is not None else "—"
        status = "通过" if r["cal16_ok"] else r["cal16_reason"]
        lines.append(f"| {r['id']} | {r['index']} | {r['coils']} | {r['sampled']}/{r['native_pe']} | "
                     f"{r['zf_nrmse']:.3%} | {r['cal24_nrmse']:.3%} | {r['gain24_pp']:+.3f} | "
                     f"{small} | {delta} | {status} |")
    lines.append("")
    for name, label in (("gain24_pp", "基线相对零填充的改善"), ("delta_pp", "缩小校准块后的变化")):
        s = stats[name]
        if s["count"]:
            lines.append(f"- {label}共 {s['count']} 对，中位数 {s['median']:+.3f} 个百分点，"
                         f"范围 {s['minimum']:+.3f} 至 {s['maximum']:+.3f}。"
                         f"正值 {s['positive']}，负值 {s['negative']}。")
        else:
            lines.append(f"- {label}无有效配对。")
    lines += ["", "## 求解和支持检查", "",
              "| 卷 | 校准块 | 裁剪区内 maps 非零比例 | 校准秒 | 求解秒 | 步数 | 正规方程相对残差 | 停止原因 |",
              "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        for w in (24, 16):
            prefix = f"cal{w}_"
            values = [format(r[prefix+k], fmt) if r.get(prefix+k) is not None else "—"
                      for k, fmt in (("crop_support_fraction", ".2%"), ("calibration_s", ".3f"),
                                     ("solve_s", ".3f"), ("iterations", "d"), ("rel_residual", ".3e"))]
            lines.append(f"| {r['id']} | {w}×{w} | " + " | ".join(values) +
                         f" | {r[prefix+'reason'] or r[prefix+'stop']} |")
    lines += ["", "## 复核与解释", "",
              "编码采用中心化正交 FFT。计算 RSS(Fᴴy) 和 RSS(Sx̂)，按已审计的中心裁剪与文件 RSS 比较。"
              "NRMSE 使用全裁剪区域的原始幅度，未按方法缩放或排除 maps 为零的像素。"
              "同一示例共用参考第 99.9 百分位显示上限。预先指定的图像如下。", "",
              "![D01 配对对照](D01.png)", "", "![D03 配对对照](D03.png)", "",
              "单组 ESPIRiT 使用 6×6 核、SVD 阈值 0.02、特征值截断 0.95 和 50 次幂迭代。"
              "两组均最小化 ½‖Ax−y‖² + 0.01/2 ‖x‖²。零初值 CG 最多 80 步，相对容差 1e−5。"
              "使用 NumPy 前向和伴随复算正规方程相对残差。校准与求解分别计时，CPU 两卷并发，"
              "计时含各自构造及执行，不含审计、哈希、绘图与独立残差复核。", "",
              "从冻结索引和原始中间层独立重建测量，核对两组输入、校准块、参考及共用零填充哈希。"
              "结果仅描述这些开发切片。参考含噪且共享输入数据，未确认受试者独立性。"]
    lines += ["", "### 预指定示例的支持检查", "",
              "对照输出非零像素数与裁剪区内 maps 有效像素数。两者一致时，统计零输出区占全裁剪区平方误差的比例。"
              "这里包含背景噪声，不能据此断言丢失了相同比例的组织信号。未改变评价区域或重缩放数据。", "",
              "| 卷 | 校准块 | 有效面积 | 零输出区平方误差占比 | 输出与参考 L2 范数比 |",
              "|---|---|---:|---:|---:|"]
    for e in stats["examples"]:
        lines.append(f"| {e['id']} | {e['block']}×{e['block']} | {e['active_fraction']:.2%} | "
                     f"{e['zero_region_sse_fraction']:.2%} | {e['amplitude_norm_ratio']:.4f} |")
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main(dev, selection, out):
    require(not out.resolve().is_relative_to(Path(__file__).resolve().parents[1]), "Use external output")
    config = read(out/"config.json")
    for path in (selection, dev/"manifest.csv", dev/"conditions.csv", dev/"pe_indices.json",
                 Path(__file__).with_name("wp2_pair.py")):
        require(sha(path) == config["frozen"][path.name], "Frozen file changed")
    meta = read(out/"measurements.json")
    frozen = read(dev/"pe_indices.json")
    sources = {v["id"]:v for v in read(selection)["volumes"]}
    rows, checks = [], []
    for key, row in zip(IDS, table(dev/"manifest.csv"), strict=True):
        item = meta[key]
        require(item["index"] == int(row["index"]) and row["id"] == key and
                item["crop"] == json.loads(row["crop"]), "Slice or crop changed")
        runs = [read(out/f"{key}_{w}.json") for w in (24, 16)]
        with h5py.File(sources[key]["path"], "r") as f:
            i = item["index"]
            check_pair(item, runs, f["kspace"][i], f["reconstruction_rss"][i], frozen[key+"_R2"])
        rows.append(paired_row(item, *runs))
        if key in EXAMPLES:
            checks.extend(figure(out, item, runs))
    stats = {k:summarize(rows, k) for k in ("gain24_pp", "relative_gain24_pct", "gain16_pp", "delta_pp")}
    stats["examples"] = checks
    write_csv(out/"paired.csv", rows)
    write_json(out/"stats.json", stats)
    report(out, rows, stats)
    print(stats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("dev", "selection", "out"):
        ap.add_argument("--"+name, type=Path, required=True)
    args = ap.parse_args()
    main(args.dev, args.selection, args.out)
