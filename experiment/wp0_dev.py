"""Bounded AXT2 development sample. Source crosswalk and all outputs stay local."""
import argparse
import csv
import hashlib
import json
import shutil
import tarfile
from pathlib import Path, PurePosixPath

import h5py
import numpy as np

from experiment.wp0_slice import ACS, audit, center_run


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def new_dir(path):
    path = path.resolve()
    if path.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Use a fresh directory outside the repository")
    path.mkdir(parents=True, exist_ok=False)
    return path


def select(prior, root, archive, cache):
    """Freeze order before reviewing slice characteristics. Never extract member paths."""
    prev = json.loads(prior.read_text(encoding="utf-8"))
    proof = prev["provenance"]
    first = PurePosixPath(proof["member"])
    local = root / first.name
    if (prev["status"] != "verified" or prev["acquisition"] != "AXT2"
            or archive.name != proof["archive"] or sha(local) != proof["sha256"]):
        raise ValueError("Prior verified volume or archive changed")
    cache = new_dir(cache)
    volumes = [dict(id="D01", path=str(local.resolve()), member=str(first), sha256=proof["sha256"],
                    origin="previously_viewed", previous_index=prev["slice_index"])]
    skipped = []
    names, hashes = {first.stem.casefold()}, {proof["sha256"]}
    # The only previously verified local volume is D01. Use its archive directory exclusively.
    with tarfile.open(archive, "r:*") as tf:
        for m in tf:
            name = PurePosixPath(m.name)
            if not m.isfile() or name.suffix.lower() not in (".h5", ".hdf5"):
                continue
            if name.parent != first.parent or "_AXT2_" not in name.name.upper():
                skipped.append(dict(member=m.name, reason="outside AXT2 selection"))
            elif name.stem.casefold() in names:
                if name == first:
                    with tf.extractfile(m) as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != proof["sha256"]:
                            raise ValueError("Prior archive member changed")
                skipped.append(dict(member=m.name, reason="duplicate volume ID"))
            else:
                if m.size > 2**30 or shutil.disk_usage(cache).free < m.size + 2**30:
                    raise ValueError("Check member size and local capacity")
                key = f"D{len(volumes)+1:02d}"
                temp = cache / "member.part"
                with tf.extractfile(m) as stream, temp.open("xb") as dst:
                    shutil.copyfileobj(stream, dst, length=2**20)
                digest = sha(temp)
                if digest in hashes:
                    skipped.append(dict(member=m.name, reason="duplicate SHA-256"))
                    temp.unlink()
                else:
                    target = cache / (key + ".h5")
                    temp.rename(target)
                    volumes.append(dict(id=key, path=str(target), member=m.name, sha256=digest,
                                        origin="archive_development"))
                    hashes.add(digest)
                    names.add(name.stem.casefold())
            if len(volumes) == 8 or len(skipped) + len(volumes) >= 33:
                break
    write_json(cache / "selection.json", dict(prior=str(prior.resolve()), archive=str(archive.resolve()),
               prior_sha256=sha(prior), volumes=volumes, skipped=skipped,
               rule="prior + first distinct AXT2 in member order to 8, at most 32 HDF5 entries"))
    print("Frozen volumes:", len(volumes), "Skipped entries:", len(skipped))


def inspect(item):
    record = dict(id=item["id"], use="development_only", origin=item["origin"],
                  scope="middle_slice_only", eligible=False, exclusion="")
    try:
        path = Path(item["path"])
        if sha(path) != item["sha256"]:
            raise ValueError("Volume digest changed")
        with h5py.File(path, "r") as f:
            n, c, h, w = f["kspace"].shape
            i = n // 2
            record.update(contrast=str(f.attrs.get("acquisition")), slices=n, index=i, coils=c,
                          ro=h, pe_grid=w, kspace_dtype=str(f["kspace"].dtype),
                          stored_mask="mask" in f, rss_present="reconstruction_rss" in f)
            if record["contrast"] != "AXT2":
                raise ValueError("Acquisition is not AXT2")
            if item.get("previous_index", i) != i:
                raise ValueError("Previous index is not the middle slice")
            a, _, k = audit(f, i)
            g = a.get("geometry", {})
            record.update(pe_axis=a["pe_axis"], xml_pe_limits=g.get("pe_limits"),
                          xml_pe_factor=g.get("pe_factor"), nonzero_columns=a["nonzero_columns"],
                          center_run=a.get("native_center_run"), rss_shape=g.get("reconSpace", {}).get("size"),
                          crop=a.get("crop_ro_pe"), reference_ok=a["reference_checked"],
                          rss_relative_l2=a.get("rss_rel_difference"), acs24_ok=a.get("acs_ok"))
            if k is None or a["mode"] != "retrospective":
                raise ValueError(a.get("reason", "Incomplete native grid or unverified RSS"))
            support = np.any(k != 0, axis=(0, 1))
            record.update(eligible=True, native_pe=int(support.sum()))
            return record, a, support
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        record["exclusion"] = str(exc)
        return record, locals().get("a", {}), None


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def half_up(num, den):
    return (2*num + den) // (2*den)


def budget_mask(support, target):
    """Exact count. Sample sorted outer indices at bin midpoints, without replacement."""
    dc = support.size // 2
    start = dc - ACS // 2
    mask = np.zeros_like(support, dtype=bool)
    mask[start:start + ACS] = True
    n = half_up(int(support.sum()), target)
    if n < ACS or mask.sum() != ACS or np.any(mask & ~support):
        raise ValueError("Insufficient budget or missing ACS")
    allowed = support & ~mask
    # Guard both edges so an adjacent periodic sample cannot extend the center.
    allowed[max(0, start-1):start+ACS+1] = False
    pool = np.flatnonzero(allowed)
    count = n - ACS
    if count > pool.size:
        raise ValueError("Too few outer lines beyond the two guard positions")
    if count:
        chosen = (2*np.arange(count) + 1) * len(pool) // (2*count)
        mask[pool[chosen]] = True
    if mask.sum() != n or np.any(mask & ~support) or center_run(mask) != [start, start+ACS]:
        raise ValueError("Invalid sampled support")
    return mask


def budget_row(key, support, target, coils):
    mask = budget_mask(support, target)
    dc = len(mask) // 2
    start = dc - ACS // 2
    lo, hi = center_run(mask)
    total, n = int(support.sum()), int(mask.sum())
    outer = mask.copy()
    outer[start:start + ACS] = False
    # Split each side of ACS by distance from the edge of ACS to that side's limit.
    left, right = np.flatnonzero(support)[[0, -1]]
    a = (left + start) // 2
    b = (right + 1 + start + ACS) // 2
    bands = [int(x.sum()) for x in (outer[a:start], outer[start+ACS:b], outer[:a], outer[b:])]
    row = dict(id=key, target_R=target, native_pe=total, sampled=n, acs=ACS,
               acs_start=start, acs_stop=start+ACS, center_start=lo, center_stop=hi,
               center_lines=hi-lo, effective_R=total/n, non_acs=n-ACS,
               inner_neg=bands[0], inner_pos=bands[1], outer_neg=bands[2], outer_pos=bands[3],
               kernel=6, patch_rows=(ACS-6+1)**2, patch_columns=36*coils,
               wide_calibration_matrix=(ACS-6+1)**2 < 36*coils)
    for percent in (10, 20):
        h = half_up((n-ACS)*percent, 100)
        row[f"H{percent}"] = h
        row[f"R_theta{percent}"] = total/(n-h)
        row[f"line_gate{percent}"] = h >= 6 and min(bands) >= 1 and h <= sum(bands)
    return row, np.flatnonzero(mask).tolist()


def summarize(out, source, records, rows):
    ids = [r["id"] for r in records if r["eligible"]]
    skipped = source["skipped"]
    lines = ["# AXT2 开发数据审计", "",
             f"已查看的本地样例 1 卷，顺序检查归档 {len(records)-1+len(skipped)} 个 HDF5 条目。"
             f"选定 {len(records)} 卷，中间层通过 {len(ids)} 卷，审计排除 {len(records)-len(ids)} 卷。",
             "按归档顺序取相同目录的 AXT2，卷名主干忽略大小写或 SHA-256 相同即去重。"
             "登记后不按结果换卷。只验证卷级身份，受试者独立性未知。",
             "D01 已在上一轮查看。所有选定卷仅供开发，不能作为盲测。每卷仅检查存储索引 N//2，"
             "不代表其余切片。支持由 XML、可用 mask 与实测网格共同核对。"
             "参考要求同层文件 RSS 与中心裁剪后复算值的相对 L2 差小于 1e-5。", ""]
    for reason in sorted({s["reason"] for s in skipped}):
        lines.append(f"- {reason} × {sum(s['reason'] == reason for s in skipped)}")
    for r in records:
        if not r["eligible"]:
            lines.append(f"- {r['id']} 排除，{r['exclusion']}")
    lines += ["", "## 中间切片", "", "| 卷 | 索引 / 层数 | 线圈 | RO × PE | 可用 PE | RSS 相对差 |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in records:
        if r["eligible"]:
            lines.append(f"| {r['id']} | {r['index']} / {r['slices']} | {r['coils']} | "
                         f"{r['ro']} × {r['pe_grid']} | {r['native_pe']} | {r['rss_relative_l2']:.3e} |")
    lines += ["", "## 精确采样预算", "",
              "| 可用卷 | 原生 PE | 目标 R | 总线 | ACS | 连续中心 | 有效 R | 非 ACS | H10 / H20 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for target, width in sorted({(r["target_R"], r["native_pe"]) for r in rows}):
        group = [r for r in rows if (r["target_R"], r["native_pe"]) == (target, width)]
        r = group[0]
        lines.append(f"| {', '.join(x['id'] for x in group)} | {width} | {target} | {r['sampled']} | "
                     f"{ACS} | {r['center_lines']} | {r['effective_R']:.4f} | {r['non_acs']} | "
                     f"{r['H10']} / {r['H20']} |")
    lines += ["", "总线数和 H 都四舍五入，H 的分母是已采非 ACS 线数。两侧非 ACS 空间各按距离平分内外带。"
              "line_gate 仅检查 H≥6、正负内外四区各有线可用。R_theta 是留出后加速率。未实际留出或检查信号。",
              "先预留中心 24 线，两侧紧邻的各一线不采。其余允许索引按升序等分，取每格中点向下取整。"
              "两档共用校准区，外围掩膜不要求嵌套。采用相同索引比较同一档内的方法。",
              "24×24 校准区可放置 361 个 6×6 窗口，每行有 36×线圈数 个元素。"
              "行数少于列数时需注意秩与稳定性。仅检查尺寸，未运行 ESPIRiT 或 CG。", ""]
    if rows:
        lines += ["建议主条件为 2×、压力条件为 4×，固定 ACS24。2× 外围信息较多，4× 只收紧总预算。"
                  "下一轮先在通过的中间层上用 2× 对照零填充与 CG，固定同一份输入和校准区，"
                  "采用同一中心裁剪与 RSS 尺度，逐卷配对报告。4× 复用相同卷，保留失败记录。"]
    else:
        lines += ["无合格回顾对照样例。仅保留支持审计，暂不推荐采样比较。"]
    (out / "summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(selection, out):
    source = json.loads(selection.read_text(encoding="utf-8"))
    out = new_dir(out)
    records, audits, supports = [], {}, {}
    for item in source["volumes"]:
        record, detail, support = inspect(item)
        records.append(record)
        audits[item["id"]] = detail
        if support is not None:
            supports[item["id"]] = support
        print(record)
    write_json(out / "audit_details.json", audits)
    rows, masks = [], {}
    for record in records:
        key = record["id"]
        if key not in supports:
            continue
        for target in (2, 4):
            try:
                row, indices = budget_row(key, supports[key], target, record["coils"])
            except ValueError as exc:
                record[f"R{target}_exclusion"] = str(exc)
                continue
            rows.append(row)
            masks[f"{key}_R{target}"] = indices
    write_csv(out / "manifest.csv", records)
    write_csv(out / "conditions.csv", rows)
    write_json(out / "pe_indices.json", masks)
    write_json(out / "selection_record.json", dict(selection_sha256=sha(selection),
               volume_count=len(records), eligible=len(supports), skipped=len(source["skipped"])))
    summarize(out, source, records, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.prior:
        select(args.prior, args.root, args.archive, args.cache)
    run(args.cache / "selection.json", args.out)
