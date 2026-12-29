#!/usr/bin/env python3
"""第 52 帧专用的只读回归检查。用法
python dsa_v5_guard.py outputs_v4 outputs_v5 --self-test
需 numpy、scipy、Pillow。退出码 0 表示通过，1 表示不通过，2 表示输入错误。
在独立暂存目录中生成新版，检查通过后再发布。此脚本不写文件、不改旧版。
坐标及编号只用于验收，未用于分割。通过不代表连接有临床真值证据。
"""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import label
from scipy.spatial import cKDTree

TARGETS = {92: "T019", 94: "T153", 98: "T169"}
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from project_config import require_field
OLD_ENDS = require_field('ends')
TOL = 2.0


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(d, version):
    rows = {}
    with (d / "edges_table.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            flag = row["in_final_tree"].strip().lower()
            check(flag in {"0","1","true","false"}, "无法判读入树标志")
            if flag in {"1","true"}:
                b = int(row["branch_id"])
                check(b > 0 and b not in rows, f"非法或重复分支 B{b}")
                rows[b] = row
    poly = {}
    src = json.loads((d / f"edge_polylines_v{version}.json").read_text(encoding="utf-8-sig"))
    for k, v in src.items():
        p = np.asarray(v, dtype=float)
        check(p.ndim == 2 and p.shape[1] == 2 and len(p) > 0, f"B{k} 非有效折线")
        check(np.all((0 <= p) & (p < 512) & (p == np.floor(p))), f"B{k} 坐标越界或非整数")
        check(int(k) not in poly, "重复的折线编号")
        poly[int(k)] = p.astype(np.int32)
    with Image.open(d / "centerline_tree_mask_1px.png") as f:
        m = np.asarray(f.convert("L"))
    check(m.shape == (512,512) and set(np.unique(m).tolist()) in ({0,1},{0,255}), "需 512×512 黑白二值图")
    return rows, poly, m > 0


def geometry(rows, poly, mask):
    """检查有根树、逐边连通和独立重绘，同时统计保留的重叠。"""
    check(set(rows) == set(poly), "入树边与折线编号不一致")
    raster = np.zeros_like(mask)
    nodes, incoming, groups = {}, {}, {}
    rev = sib = aba = 0

    def shared(a, b):
        n = min(len(a), len(b))
        return int(np.cumprod((a[:n] == b[:n]).all(axis=1)).sum()) > 1

    for b, a in poly.items():
        r = rows[b]
        check(np.all(np.abs(np.diff(a, axis=0)) <= 1), f"B{b} 不是八连通")
        s, t = int(r["from_node_id"]), int(r["to_node_id"])
        check(t not in incoming, f"节点 {t} 有多个父边")
        incoming[t] = b
        groups.setdefault(s, []).append(b)
        for name, n, p in [("from",s,a[0]), ("to",t,a[-1])]:
            xy = (float(r[name + "_x"]), float(r[name + "_y"]))
            check(nodes.setdefault(n, xy) == xy == tuple(p), f"B{b} 的节点坐标不一致")
        raster[a[:,1],a[:,0]] = True
        aba += int(np.sum((a[2:] == a[:-2]).all(axis=1)))
    check(len(nodes) == len(rows) + 1, "根节点数量异常")
    for b, r in rows.items():
        parent = int(r["parent_branch_id"])
        check(incoming.get(int(r["from_node_id"]),0) == parent, f"B{b} 的父边错误")
        if parent:
            rev += int(shared(poly[b], poly[parent][::-1]))
        x, seen = b, set()
        while x:
            check(x not in seen, f"B{b} 的祖先中有环")
            seen.add(x)
            x = int(rows[x]["parent_branch_id"])
    for group in groups.values():
        sib += sum(shared(poly[i], poly[j]) for i,j in combinations(group,2))
    check(np.array_equal(raster,mask), f"重绘与 PNG 相差 {np.sum(raster ^ mask)} 像素")
    check(label(mask, np.ones((3,3)))[1] == 1, "二值图不连通")
    return {"父子回走边":rev,"兄弟共用前缀对":sib,"单边折返次数":aba}


def ancestry(b, rows):
    while b:
        yield b
        b = int(rows[b]["parent_branch_id"])


def ordered_cover(old, new):
    """按正向次序单调匹配，避免只看像素并集时把不同支段拼作同一条。"""
    j = 0
    for q in old:
        hits = np.flatnonzero(np.linalg.norm(new[j:] - q, axis=1) <= TOL)
        if not len(hits):
            return False
        j += int(hits[0])
    return True


def targets(v4, v5):
    _, old, _ = v4
    rows, poly, _ = v5
    paths, details = {}, {}
    for b, name in TARGETS.items():
        members = {k for k,r in rows.items() if str(r["v4_branch_id"]).strip() == str(b)}
        check(members, f"{name} 缺少 V4 的 B{b} 身份")
        q = old[b]
        check(len(q) > 10, f"{name} 基线过短")
        # 只豁免最前 5 像素弧长，用于移动分叉。其余所有采样点和远端逐一检查。
        dist = np.r_[0,np.cumsum(np.linalg.norm(np.diff(q, axis=0),axis=1))]
        core = q[dist >= 5]
        choices = []
        for end in sorted(members):
            chain = []
            for j in ancestry(end,rows):
                if j not in members:
                    break
                chain.append(j)
            a = np.vstack([poly[j] for j in reversed(chain)])
            tip = float(np.linalg.norm(a[-1] - q[-1]))
            if tip <= TOL and ordered_cover(core,a):
                choices.append((tip, chain, a))
        check(choices, f"{name} 的同身份、同方向连续路径未保留主体或末端")
        tip, chain, arr = min(choices, key=lambda v:v[0])
        paths[b] = (chain, arr)
        details[name] = {"对应边":chain[::-1],"主体点数":len(core),"末端距离":round(tip,3)}
    a, x = paths[94]
    b, y = paths[98]
    check(set(a).isdisjoint(ancestry(b[0],rows)) and set(b).isdisjoint(ancestry(a[0],rows)),
          "右侧两支变成同一条祖先路径")
    check(cKDTree(x).query(y)[0].min() > 1.42, "右侧两支发生相触或短接")
    return details


def verify(v4, v5):
    stat = geometry(*v5)
    check(all(v5[2][y,x] for x,y in OLD_ENDS), "原 11 个端点有遗漏")
    details = targets(v4,v5)
    tree = cKDTree(np.argwhere(v5[2])[:,::-1])
    # 对其余细支增加全图覆盖告警。近邻覆盖本身不等价于分支身份保留。
    misses = {}
    for b, r in v4[0].items():
        if float(r["mean_radius_px"]) <= 3.0:
            q = v4[1][b]
            dist = np.r_[0,np.cumsum(np.linalg.norm(np.diff(q, axis=0),axis=1))]
            n = int(np.sum(tree.query(q[dist >= 5])[0] > TOL))
            if n:
                misses[b] = n
    check(not misses, f"其他 V4 细支有主体或远端像素超出 2 px，需人工复核 {misses}")
    return {"三条目标":details, "原11端点":11, "像素数":int(v5[2].sum()), "拓扑提醒":stat}


def self_test(v4,v5):
    """只在内存构造反例。身份测试中保留所有几何和 PNG，确保不会仅凭像素通过。"""
    rows,poly,mask = v5
    names = []
    def reject(test, rows2, poly2):
        try:
            verify(v4,(rows2,poly2,mask))
        except ValueError:
            names.append(test)
        else:
            raise ValueError(f"负例未拦截 {test}")
    for b in TARGETS:
        ids = {i for i,r in rows.items() if str(r["v4_branch_id"]).strip() == str(b)}
        reject(f"删除 B{b} 但保留掩码", {k:r for k,r in rows.items() if k not in ids},
               {k:v for k,v in poly.items() if k not in ids})
        reject(f"伪造 B{b} 身份且几何不变",
               {k:dict(r,v4_branch_id="0") if k in ids else r for k,r in rows.items()}, poly)
    swap = {"94":"98", "98":"94"}
    reject("交换右侧两支身份且几何不变",
           {k:dict(r,v4_branch_id=swap.get(r["v4_branch_id"],r["v4_branch_id"])) for k,r in rows.items()}, poly)
    return names


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("v4",type=Path)
    cli.add_argument("v5",type=Path)
    cli.add_argument("--self-test",action="store_true",help="增加内存负例测试")
    args = cli.parse_args()
    try:
        v4,v5 = load(args.v4,4),load(args.v5,5)
        geometry(*v4)
        check(len(v4[0]) == 141 and v4[2].sum() == 5003, "请检查第 52 帧 V4 基线")
    except Exception as exc:
        print(f"输入错误：{exc}", file=sys.stderr)
        return 2
    try:
        out = verify(v4,v5)
        if args.self_test:
            out["已拦截的内存负例"] = self_test(v4,v5)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"未通过：{exc}",file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
