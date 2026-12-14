"""Support changes and squared-error localization for the two prespecified cutoffs."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from PIL import Image

from experiment.wp0_dev import write_csv
from experiment.wp2_compare import regions
from experiment.wp2_crop import CASES
from experiment.wp2_pair import digest, read, require
from experiment.wp2_r4 import foreground


def decompose(key, ref, fg, cg95, cg90, active95, active90):
    groups = dict(retained=active95 & active90, added=~active95 & active90,
                  outside=~active95 & ~active90, lost=active95 & ~active90)
    require(np.all(sum(groups.values()) == 1), "Nonexclusive regions")
    energy = np.sum(ref.astype(np.float64)**2)
    old = (cg95.astype(np.float64)-ref)**2
    new = (cg90.astype(np.float64)-ref)**2
    rows = []
    for name, mask in groups.items():
        before, after = old[mask].sum(), new[mask].sum()
        rows.append(dict(id=key, region=name, pixels=int(mask.sum()), fg_pixels=int((mask & fg).sum()),
                         sse95=before, sse90=after, delta_sse=after-before,
                         delta_per_1k=1000*(after-before)/energy,
                         fg_delta_per_1k=1000*(new-old)[mask & fg].sum()/energy,
                         bg_delta_per_1k=1000*(new-old)[mask & ~fg].sum()/energy))
    require(np.isclose(sum(r["delta_sse"] for r in rows), new.sum()-old.sum(),
                       rtol=1e-9, atol=1e-12*energy), "SSE components disagree")
    return rows,groups


def analyze(out, key):
    meta = read(out/f"{key}_input.json")
    logs = {s:read(out/f"{key}_{s}.json") for s in ("95","90")}
    require(logs["95"]["reproduced"], "Original not reproduced")
    with np.load(out/f"{key}_base.npz") as data, np.load(out/f"{key}_relaxed.npz") as extra:
        ref, fg, eig = data["ref"], data["fg"], data["eigenvalue"]
        images = dict(zf=data["zf"],cg95=data["cg95"],cg90=extra["cg90"])
        supports = dict(cg95=data["active95"],cg90=extra["active90"])
    require(digest(ref)==meta["ref_sha"] and digest(images["zf"])==meta["zf_sha"]
            and digest(fg)==meta["fg_sha"] and np.array_equal(fg,foreground(ref)[0]), "Shared data changed")
    row = {k:meta[k] for k in ("id","index","coils","sampled","native_pe","calibration_s",
                              "foreground_threshold","y_sha","mask_sha","ref_sha","block_sha","eig_sha")}
    measured, _ = regions(key,ref,fg,images,supports)
    for r in measured:
        name = r["method"]
        for field in ("full_nrmse","fg_nrmse","bg_nrmse"):
            row[f"{name}_{field}"] = r[field]
        if name == "zf":
            continue
        s = name[-2:]
        log, active = logs[s], supports[name]
        require(log["converged"] and log["rel_residual"] <= 1e-5 and
                all(log[f]==meta[f] for f in ("mask_sha","y_sha","ref_sha")), "Solve mismatch")
        require(digest(active)==log["active_sha"] and np.array_equal(active, eig>int(s)/100)
                and not images[name][~active].any(), "Unexpected support")
        require(abs(r["full_nrmse"]-log["nrmse"])<1e-6, "Magnitude mismatch")
        row[name+"_coverage"] = active.mean()
        row[name+"_fg_coverage"] = active[fg].mean()
        for f in ("measurement_residual","rel_residual","seconds","iterations","stop"):
            row[name+"_"+f] = log[f]
    for field in ("full","fg","bg"):
        row[field+"_delta_pp"] = 100*(row[f"cg90_{field}_nrmse"]-row[f"cg95_{field}_nrmse"])
    row["overall_better_fg_worse"] = row["full_delta_pp"]<0 and row["fg_delta_pp"]>0
    parts, groups = decompose(key,ref,fg,images["cg95"],images["cg90"],supports["cg95"],supports["cg90"])
    for part in parts:
        row[part["region"]+"_pixels"] = part["pixels"]
        row[part["region"]+"_delta_per_1k"] = part["delta_per_1k"]
    require(not row["lost_pixels"], "Reverse support loss; inspect eigenvalue field")
    return row,parts,(ref,images,groups)


def plot(path, items):
    fig = Figure(figsize=(15,13.9), dpi=145, facecolor="#f5f7fa")
    axes = fig.subplots(4,5)
    fig.subplots_adjust(left=.062,right=.98,top=.894,bottom=.094,wspace=.04,hspace=.048)
    fig.text(.063,.958,"Where does the error change?",fontsize=22,weight="bold",color="#112c43")
    fig.text(.063,.931,"Four selected development slices     /     R = 2     /     24 × 24 calibration     /     "
             "ESPIRiT eigenvalue cutoff  0.95 → 0.90",fontsize=12,color="#35536d")
    for ax, label in zip(axes[0],("RSS reference","Map support","Abs. error  ·  0.95",
                                  "Abs. error  ·  0.90","Error² change")):
        ax.set_title(label,size=12,weight="bold",pad=9,color="#112c43")
    for i,(key,(ref,images,g)) in enumerate(items.items()):
        peak = float(np.percentile(ref,99.9))
        a,b = [(images[n].astype(float)-ref)/peak for n in ("cg95","cg90")]
        cats = g["retained"].astype(int)+2*g["added"]+3*g["lost"]
        axes[i,0].imshow(ref/peak,cmap="gray",vmin=0,vmax=1,interpolation="nearest")
        axes[i,1].imshow(cats,cmap=ListedColormap(["#102437","#8299ac","#ffd05a","#ff3a86"]),
                         vmin=0,vmax=3,interpolation="nearest")
        for j,v in enumerate((a,b),2):
            axes[i,j].imshow(abs(v),cmap="magma",vmin=0,vmax=.15,interpolation="nearest")
        axes[i,4].imshow(b*b-a*a,cmap="RdBu_r",vmin=-.008,vmax=.008,interpolation="nearest")
        axes[i,0].text(-.10,.50,key,transform=axes[i,0].transAxes,rotation=90,ha="center",
                       va="center",weight="bold",size=13,color="#112c43")
        for ax in axes[i]:
            ax.set_axis_off()
    fig.text(.063,.063,"Support     navy  =  outside      /      grey  =  retained      /      gold  =  added"
             "             •             Error² change     blue  =  lower      /      red  =  higher",size=11)
    fig.text(.063,.034,"Display only: each row uses reference P99.9 as 1.  Absolute error 0–0.15.  "
             "Squared-error change −0.008 to +0.008.  Metrics use unclipped data.",size=10,color="#35536d")
    fig.savefig(path)
    with Image.open(path) as png:
        grid = np.asarray(png.convert("RGB"))
        h,w = grid.shape[:2]
        for ax in axes.flat:
            x,y,dx,dy = ax.get_position().bounds
            tile = grid[round((1-y-dy)*h):round((1-y)*h),round(x*w):round((x+dx)*w)]
            require(np.ptp(tile)>0 and tile.std()>1, "Blank panel")


def report(out,rows):
    lines = ["# R=2 开发样例的 ESPIRiT 截断排查", "",
             "依据既有开发结果选取 D03、D05、D07 和对照 D01。这是事后选例的探索性分析。"
             "数据含噪，未验证受试者独立性。仅用于决定是否继续独立验证。", "",
             "每卷只校准一次。SigPy 0.1.27 在输出阶段保留最大特征值严格大于 crop 的像素。"
             "取 0.90 的输出和特征值场，再在副本上施加 >0.95。原图复现通过后才运行 0.90 的 CG。"
             "固定 24×24 校准块、6×6 核、SVD 阈值 0.02、50 次幂迭代、λ=0.01、相对容差 1e−5、上限 80 步。", "",
             "## 幅度 NRMSE", "",
             "每格按全裁剪区 / 前景 / 背景列出。参考前景为文件 RSS ≥ 同层参考第 99.9 百分位的 20%。"
             "每区以该区参考 L2 范数归一，未按方法单独缩放。变化为 0.90 减 0.95，单位为百分点。", "",
             "| 卷 | 零填充 | CG 0.95 | CG 0.90 | 全图变化 | 前景变化 | 背景变化 |",
             "|---|---|---|---|---:|---:|---:|"]
    for r in rows:
        cells = [" / ".join(f"{r[n+'_'+f+'_nrmse']:.4%}" for f in ("full","fg","bg"))
                 for n in ("zf","cg95","cg90")]
        cells.extend(f"{r[k+'_delta_pp']:+.5f}" for k in ("full","fg","bg"))
        lines.append("| "+r["id"]+" | "+" | ".join(cells)+" |")
    trade = [r["id"] for r in rows if r["overall_better_fg_worse"]]
    lines += ["", "全图误差下降但前景误差上升的样例为 "+("、".join(trade) if trade else "零例")+"。"
              "差值按未舍入数值计算。", "", "## 支持与误差贡献", "",
              "覆盖率按裁剪区及参考前景分别计算。每区贡献为 1000 × (SSE90 − SSE95) / 全裁剪区参考能量。"
              "负值表示平方误差下降。分区互斥，详见 regions.csv。", "",
              "| 卷 | 裁剪区覆盖 95→90 | 前景覆盖 95→90 | 原已覆盖 | 新覆盖 | 仍未覆盖 | 反向丢失像素 |",
              "|---|---|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['id']} | {r['cg95_coverage']:.3%} → {r['cg90_coverage']:.3%} | "
                     f"{r['cg95_fg_coverage']:.3%} → {r['cg90_fg_coverage']:.3%} | "
                     f"{r['retained_delta_per_1k']:+.5f} | {r['added_delta_per_1k']:+.5f} | "
                     f"{r['outside_delta_per_1k']:+.5f} | {r['lost_pixels']} |")
    lines += ["", "![误差位置图](error_locations.png)", "",
              "支持图中黄色为新增覆盖，灰色为原有支持，深蓝色为两组均未覆盖。"
              "最右列蓝色为平方误差减少，红色为增加。颜色限幅仅用于显示。"
              "更接近含噪 RSS 参考不能证明恢复了真实低信号结构。", "",
              "## 运行记录", "", "测量域残差为 ‖Ax−y‖₂ / ‖y‖₂，使用完整保留测量和对应 maps。"
              "停止依据为正规方程相对残差。校准时间每卷仅发生一次，CPU 两卷并发计时。", "",
              "| 卷 | crop | 测量残差 | 正规残差 | 步数 | 停止 | 共享校准秒 | 求解秒 |",
              "|---|---:|---:|---:|---:|---|---:|---:|"]
    for r in rows:
        for tag in ("95","90"):
            p = "cg"+tag+"_"
            t = f"{r['calibration_s']:.3f}" if tag=="95" else "复用"
            lines.append(f"| {r['id']} | 0.{tag} | {r[p+'measurement_residual']:.5%} | "
                         f"{r[p+'rel_residual']:.3e} | {r[p+'iterations']} | {r[p+'stop']} | "
                         f"{t} | {r[p+'seconds']:.3f} |")
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main(out):
    require(not out.resolve().is_relative_to(Path(__file__).resolve().parents[1]), "Use external output")
    rows,parts,items = [],[],{}
    for key in CASES:
        row,regions_,items[key] = analyze(out,key)
        rows.append(row)
        parts.extend(regions_)
    write_csv(out/"paired.csv",rows)
    write_csv(out/"regions.csv",parts)
    plot(out/"error_locations.png",items)
    report(out,rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args().out)
