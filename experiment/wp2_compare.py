"""Read-only R=2 source, paired R=4 contrasts and fixed reference-region diagnostics."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

from experiment.wp0_dev import sha, write_csv, write_json
from experiment.wp0_slice import center_run, crop, preview
from experiment.wp2_pair import IDS, digest, nrmse, read, require
from experiment.wp2_r4 import FOCUS, RULE, foreground
from experiment.wp2_report import summarize


def contrast(row):
    for r in (2, 4):
        a, b = (row.get(f"r{r}_cg{w}_nrmse") for w in (24, 16))
        row[f"delta{r}_pp"] = None if a is None or b is None else 100*(b-a)
    x, y = row["delta2_pp"], row["delta4_pp"]
    row["interaction_pp"] = None if x is None or y is None else y-x


def regions(key, ref, fg, images, supports):
    """Decompose SSE with a common denominator. Do not add or subtract region NRMSEs."""
    ref = ref.astype(np.float64)
    energy = ref**2
    total = energy.sum()
    rows, parts = [], []
    errors = {name:(image.astype(np.float64)-ref)**2 for name,image in images.items()}
    for name, e in errors.items():
        row = dict(id=key, method=name, full_nrmse=float(np.sqrt(e.sum()/total)),
                   sse=float(e.sum()), reference_energy=float(total))
        for label, mask in (("fg", fg), ("bg", ~fg)):
            power = float(energy[mask].sum())
            row[label+"_pixels"] = int(mask.sum())
            row[label+"_nrmse"] = float(np.sqrt(e[mask].sum()/power)) if power else None
            row[label+"_sse_fraction"] = float(e[mask].sum()/e.sum()) if e.sum() else None
            row[label+"_sse_per_1k"] = float(1000*e[mask].sum()/total)
        if name in supports:
            zero = ~supports[name]
            row.update(zero_pixels=int(zero.sum()), zero_fg_pixels=int((zero & fg).sum()),
                       zero_fraction_of_fg=float((zero & fg).sum()/fg.sum()),
                       fg_fraction_of_zero=float((zero & fg).sum()/zero.sum()) if zero.any() else None,
                       zero_sse_fraction=float(e[zero].sum()/e.sum()) if e.sum() else None,
                       zero_fg_sse_fraction=float(e[zero & fg].sum()/e.sum()) if e.sum() else None)
            for label, mask in (("fg",fg), ("bg",~fg)):
                for location, region in (("zero",zero), ("active",~zero)):
                    idx = mask & region
                    z, c = float(errors["zf"][idx].sum()), float(e[idx].sum())
                    parts.append(dict(id=key, method=name, region=label, maps=location,
                                      pixels=int(idx.sum()), zf_sse=z, cg_sse=c,
                                      extra_per_1k=float(1000*(c-z)/total)))
            check = sum(p["extra_per_1k"] for p in parts if p["method"] == name)
            require(np.isclose(check, 1000*(e.sum()-errors["zf"].sum())/total, atol=1e-10),
                    "Regional decomposition does not add up")
        rows.append(row)
    return rows, parts


def check_inputs(key, r, meta, logs, k, ref, indices):
    mask = np.zeros(k.shape[-1], bool)
    mask[indices] = True
    y = k*mask
    require(meta["id"] == key and meta["pe_indices"] == indices and
            meta["sampled"] == len(indices) == mask.sum() and r*len(indices) == meta["native_pe"]
            and meta["R"] == r and center_run(mask) == meta["center"]
            and meta["center"][1]-meta["center"][0] == meta["acs"] == 24, "PE mismatch")
    require(digest(mask) == meta["mask_sha"] and digest(y) == meta["y_sha"] and
            digest(ref) == meta["ref_sha"] and np.array_equal(y[..., mask], k[..., mask])
            and not y[..., ~mask].any(), "Source hash mismatch")
    for width, log in logs.items():
        if not log.get("ok"):
            continue
        require(all(log[name] == meta[name] for name in ("id","mask_sha","y_sha","ref_sha","zf_sha")),
                "Unmatched pair")
        require(log["block"] == width and log["block_sha"] == digest(crop(y,(width,width)))
                and log["block_ro_pe"] == [[n//2-width//2,n//2+width//2] for n in k.shape[-2:]]
                and log["solver_input_equal"] and log["finite_maps"] and log["rel_residual"] <= 1e-5
                and log["stop"] == "relative tolerance", "Calibration or convergence mismatch")


def collect(dev, selection, r2, out):
    cfg = read(out/"config.json")
    require(cfg["foreground_rule"] == RULE, "Foreground rule changed")
    for name, value in cfg["prior_files"].items():
        require(sha(r2/name) == value, "Original R=2 file changed")
    for path in (dev/"manifest.csv", dev/"conditions.csv", dev/"pe_indices.json", selection):
        require(sha(path) == cfg["frozen"][path.name], "Frozen input changed")
    frozen = read(dev/"pe_indices.json")
    prior = read(r2/"measurements.json")
    rows, roi, parts, failures = [], [], [], []
    for key, source in zip(IDS, read(selection)["volumes"], strict=True):
        m = prior[key]
        require(key == source["id"], "Unmatched volume")
        row = dict(id=key, index=m["index"], coils=m["coils"], native_pe=m["native_pe"])
        with h5py.File(source["path"], "r") as f:
            k, ref = f["kspace"][m["index"]], f["reconstruction_rss"][m["index"]]
        error_file = out/f"{key}_failure.json"
        if error_file.exists():
            failures.append(dict(id=key, R=4, block="input", reason=read(error_file)["reason"]))
        supports, images = {}, {}
        fg, threshold = foreground(ref)
        for r, folder in ((2,r2),(4,out)):
            if r == 4 and error_file.exists():
                continue
            meta = m if r == 2 else read(out/f"{key}_input.json")
            require(meta["crop"] == m["crop"] and meta["index"] == m["index"], "Slice changed")
            runs = {w:read(folder/f"{key}_{w}.json") for w in (24,16)}
            check_inputs(key, r, meta, runs, k, ref, frozen[f"{key}_R{r}"])
            for name in ("sampled","R","acs","center","zf_nrmse","mask_sha","y_sha","ref_sha","zf_sha"):
                row[f"r{r}_{name}"] = meta[name]
            if r == 4:
                with np.load(out/f"{key}_input.npz") as stored:
                    require(np.array_equal(stored["ref"], ref) and np.array_equal(fg, stored["fg"])
                            and threshold == meta["threshold"] and digest(fg) == meta["foreground_sha"]
                            and digest(stored["zf4"]) == meta["zf_sha"], "Saved arrays changed")
                    zf4 = stored["zf4"]
                    if key in FOCUS:
                        images["zf"] = stored["zf2"]
                        require(digest(images["zf"]) == m["zf_sha"], "Wrong original zero-fill")
                panels = [("File RSS",ref),(f"Zero-filled RSS   {meta['zf_nrmse']:.2%}",zf4)]
            for w, log in runs.items():
                prefix = f"r{r}_cg{w}_"
                for field in ("ok","block_ro_pe","block_sha","crop_support_fraction","calibration_s",
                              "solve_s","iterations","stop","rel_residual","reason"):
                    row[prefix+field] = log.get(field)
                row[prefix+"nrmse"] = log.get("nrmse") if log["ok"] else None
                if not log["ok"]:
                    failures.append(dict(id=key, R=r, block=w, reason=log["reason"]))
                if r != 4:
                    continue
                if log["ok"]:
                    image = np.load(out/f"{key}_cg{w}.npy")
                    require(abs(nrmse(image,ref)-log["nrmse"]) < 1e-6, "Image score mismatch")
                    panels.append((f"CG {w}×{w}   {log['nrmse']:.2%}",image))
                if key in FOCUS and (out/f"{key}_replay{w}.json").exists():
                    replay = read(out/f"{key}_replay{w}.json")
                    if not replay["ok"]:
                        failures.append(dict(id=key,R="2 replay",block=w,reason=replay["reason"]))
                        continue
                    active = np.load(out/f"{key}_support{w}.npy")
                    require(digest(active) == log["support_sha"] and log["block_sha"] == row[f"r2_cg{w}_block_sha"]
                            and active.mean() == row[f"r2_cg{w}_crop_support_fraction"], "Support mismatch")
                    supports[f"cg{w}"] = active
                    images[f"cg{w}"] = np.load(out/f"{key}_r2cg{w}.npy")
            if r == 4 and key in FOCUS:
                preview(out/f"{key}_r4.png", panels, m["display_max"], f"{key}   /   R = 4   /   RSS NRMSE")
        contrast(row)
        rows.append(row)
        if images:
            metrics, breakdown = regions(key, ref, fg, images, supports)
            for v in metrics:
                require(abs(v["full_nrmse"]-row["r2_"+v["method"]+"_nrmse"]) < 1e-6, "R2 score mismatch")
            roi.extend(metrics)
            parts.extend(breakdown)
            if "cg24" in supports:
                zero = ~supports["cg24"]
                vmax = m["display_max"]
                panels = [("Reference",ref),("Foreground",fg*vmax),("Zero maps",zero*vmax)]
                if (fg & zero).any():
                    panels.append(("Foreground with zero maps",(fg & zero)*vmax))
                preview(out/f"{key}_regions.png", panels, vmax, f"{key}   /   R = 2   /   24×24   /   reference rule")
                errors = [(method.upper()+" absolute error",abs(arr-ref)) for method,arr in images.items()]
                preview(out/f"{key}_errors.png", errors, .3*vmax, f"{key}   /   R = 2   /   common error window")
    return rows, roi, parts, failures


def fmt(v, spec=".3%"):
    return format(v, spec) if v is not None else "—"


def markdown(out, rows, roi, parts, stats, failures):
    s = stats["interaction_pp"]
    lines = ["# 校准块缩小在两档加速率下的影响", "",
             f"有效配对 {s['count']}/8，未形成配对 {8-s['count']} 卷。失败明细见 failures.csv。"]
    if s["count"]:
        lines += [f"逐卷差中差的中位数为 {s['median']:+.3f} 个百分点，范围 {s['minimum']:+.3f} 至 "
                  f"{s['maximum']:+.3f}。其中 {s['positive']} 卷为正，{s['negative']} 卷为负。"
                  "正值表示在 4× 下缩小校准块带来的 NRMSE 增量更大。"]
        lines.append("按配对中位数，" + ("4× 的增量更大。" if s["median"] > 0 else "未见 4× 的增量更大。")
                     + "比较的是有符号变化，不取绝对值。两档外围索引不要求嵌套。")
    lines += ["", "## 全裁剪区幅度 NRMSE", "",
              "Δ 是同一档 CG16 减 CG24 的百分点变化。最后一列先在每卷内做差，再对完整配对汇总。"
              "以下均使用未缩放的原始 RSS，四舍五入仅用于显示。", "",
              "| 卷 | 2× ZF | 2× CG24 | 2× CG16 | Δ2 | 4× ZF | 4× CG24 | 4× CG16 | Δ4 | Δ4−Δ2 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        cells = [row["id"]]
        for r in (2,4):
            cells.extend(fmt(row.get(f"r{r}_{m}_nrmse")) for m in ("zf","cg24","cg16"))
            cells.append(fmt(row[f"delta{r}_pp"], "+.3f"))
        lines.append("| "+" | ".join(cells+[fmt(row["interaction_pp"], "+.3f")])+" |")
    lines += ["", "## 三张 2× 切片的误差来源", "", RULE, "",
              "各项为 1000 × 分区平方误差差额 / 全裁剪区参考能量。正值表示 CG24 的平方误差高于零填充。"
              "四区可相加，区域 NRMSE 不可相加。", "",
              "| 卷 | 前景·有效 | 前景·零 maps | 背景·有效 | 背景·零 maps | 前景净差 | 背景净差 | 总差 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in FOCUS:
        d = {(p["region"],p["maps"]):p["extra_per_1k"] for p in parts
             if p["id"]==key and p["method"]=="cg24"}
        if len(d) != 4:
            continue
        xs = [d[a,b] for a in ("fg","bg") for b in ("active","zero")]
        sums = [sum(xs[:2]),sum(xs[2:]),sum(xs)]
        lines.append(f"| {key} | "+" | ".join(f"{v:+.3f}" for v in xs+sums)+" |")
    focus24 = [v for v in roi if v["method"] == "cg24"]
    if len(focus24) == 3 and all(v["zero_fg_pixels"] == 0 for v in focus24):
        lines += ["", "三卷 CG24 的零 maps 区均与规则前景重叠 0 像素。"
                  "背景含低信号与噪声，文件 RSS 在这些像素通常仍为正；零 maps 使对应 CG 合成 RSS 为零。"
                  "全裁剪区评分保留了这部分代价。"]
    lines += ["", "下表按各自区域参考能量计算 NRMSE。零 maps 覆盖率的分母为参考前景像素数。"
              "最后两列的分母均为该方法的全裁剪区平方误差。零填充未使用 maps。", "",
              "| 卷 | 方法 | 前景 NRMSE | 背景 NRMSE | 前景中零 maps | 零 maps 误差占比 | 前景且零 maps 误差占比 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for v in roi:
        fields = ("fg_nrmse","bg_nrmse","zero_fraction_of_fg","zero_sse_fraction","zero_fg_sse_fraction")
        lines.append(f"| {v['id']} | {v['method'].upper()} | "+" | ".join(fmt(v.get(k)) for k in fields)+" |")
    lines += ["", "D03 使用原图，D05、D07 用相同校准数据恢复未保存的 R=2 图像。"
              "同卷两档在相同块宽时，校准输入 SHA-256 完全相同，复用本轮得到的 maps。"
              "复核原有支持计数和原始全图 NRMSE；原 R=2 的主指标和耗时取自原记录。"
              "区域误差可指示误差集中位置，无法单独证明 0.95 阈值造成了误差。", ""]
    for key in FOCUS:
        for name in ("r4","regions","errors"):
            if (out/f"{key}_{name}.png").exists():
                lines.append(f"![{key} {name}]({key}_{name}.png)\n")
    lines += ["## 运行明细", "", "同卷同档使用同一 Ω、测量、参考和裁剪，24 条中心线全程参与 CG。"
              "校准块的 RO 和 PE 同时缩小。单组 ESPIRiT 核 6×6、SVD 阈值 0.02、截断 0.95、幂迭代 50 次。"
              "λ = 0.01，相对残差容差 1e−5，最多 80 步。覆盖按裁剪区内非零 maps 像素比例计。"
              "CPU 两卷并发，计时含构造和执行，单位秒。仅限这 8 张开发切片。", "",
              "| 卷 | R | 实采 / 原生 | 块 | 覆盖 | 迭代 | 残差 | 校准秒 | 求解秒 | 停止 |",
              "|---|---:|---|---|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        for r in (2,4):
            for w in (24,16):
                p = f"r{r}_cg{w}_"
                cells = [row["id"], str(r), f"{row.get(f'r{r}_sampled','—')}/{row['native_pe']}", f"{w}×{w}"]
                for field,spec in (("crop_support_fraction",".2%"),("iterations","d"),("rel_residual",".3e"),
                                   ("calibration_s",".3f"),("solve_s",".3f")):
                    cells.append(fmt(row.get(p+field),spec))
                lines.append("| "+" | ".join(cells+[row.get(p+"reason") or row.get(p+"stop") or "数据不可用"])+" |")
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main(dev, selection, r2, out):
    require(not out.resolve().is_relative_to(Path(__file__).resolve().parents[1])
            and out.resolve() != r2.resolve(), "Use the R4 run folder")
    rows, roi, parts, failures = collect(dev, selection, r2, out)
    stats = {name:summarize(rows,name) for name in ("delta2_pp","delta4_pp","interaction_pp")}
    stats.update(invalid_pairs=8-stats["interaction_pp"]["count"], failures=len(failures))
    write_csv(out/"paired.csv", rows)
    write_csv(out/"regions_r2.csv", roi)
    write_csv(out/"error_parts_r2.csv", parts)
    with (out/"failures.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=["id","R","block","reason"])
        writer.writeheader()
        writer.writerows(failures)
    write_json(out/"stats.json",stats)
    markdown(out, rows, roi, parts, stats, failures)
    print(stats, failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("dev","selection","r2","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    main(**vars(parser.parse_args()))
