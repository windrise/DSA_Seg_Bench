"""Matched validation of inlet and junction candidates. Never writes a graph.

Use Gemini's DIS, Farneback and local NCC estimators with the V6 motion checks.
V8's per-frame wall is kept fixed across methods. This controls flank geometry
but the wall fit itself is not independent of the original motion estimate.
"""
from pathlib import Path
from contextlib import redirect_stdout
from typing import Tuple
import sys
import json
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/d) for d in ('v8_refine','v7_local','v6_time')]
from crosscheck import warp
from inlet import corridor, dual
from profile7 import normal, sample, need
from track import interp as bilinear
from evidence import NEAR, OTHER

def dis_pair(ref_u8: np.ndarray, src_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return dis.calc(ref_u8, src_u8, None).astype(np.float32), dis.calc(src_u8, ref_u8, None).astype(np.float32)


def farneback_pair(ref_u8: np.ndarray, src_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    f_rs = cv2.calcOpticalFlowFarneback(ref_u8, src_u8, None, 0.5, 3, 21, 3, 5, 1.2, 0).astype(np.float32)
    f_sr = cv2.calcOpticalFlowFarneback(src_u8, ref_u8, None, 0.5, 3, 21, 3, 5, 1.2, 0).astype(np.float32)
    return f_rs, f_sr


def eval_dense_flow(pts: np.ndarray, f_rs: np.ndarray, f_sr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    d = np.stack([bilinear(f_rs[..., 0], pts), bilinear(f_rs[..., 1], pts)], axis=-1)
    y = pts + d
    back = np.stack([bilinear(f_sr[..., 0], y), bilinear(f_sr[..., 1], y)], axis=-1)
    fb = np.linalg.norm(y + back - pts, axis=1)
    return y, fb


def local_ncc_shift(
    ref_u8: np.ndarray, src_u8: np.ndarray, center_xy: np.ndarray, half_patch: int = 20, search_r: int = 28
) -> Tuple[np.ndarray, float]:
    cx, cy = int(round(float(center_xy[0]))), int(round(float(center_xy[1])))
    h, w = ref_u8.shape
    rf = gaussian_filter(ref_u8.astype(np.float32), 0.7)
    sf = gaussian_filter(src_u8.astype(np.float32), 0.7)
    rhp = rf - gaussian_filter(rf, 6.0)
    shp = sf - gaussian_filter(sf, 6.0)
    y0, y1 = max(0, cy - half_patch), min(h, cy + half_patch + 1)
    x0, x1 = max(0, cx - half_patch), min(w, cx + half_patch + 1)
    tpl = rhp[y0:y1, x0:x1]
    sy0, sy1 = max(0, y0 - search_r), min(h, y1 + search_r)
    sx0, sx1 = max(0, x0 - search_r), min(w, x1 + search_r)
    res = cv2.matchTemplate(shp[sy0:sy1, sx0:sx1], tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    # Subpixel quadratic refinement around peak
    px, py = loc
    dx_sub = dy_sub = 0.0
    if 0 < px < res.shape[1] - 1:
        den = res[py, px - 1] + res[py, px + 1] - 2 * res[py, px]
        if abs(den) > 1e-6:
            dx_sub = float(np.clip((res[py, px - 1] - res[py, px + 1]) / (2 * den), -0.5, 0.5))
    if 0 < py < res.shape[0] - 1:
        den = res[py - 1, px] + res[py + 1, px] - 2 * res[py, px]
        if abs(den) > 1e-6:
            dy_sub = float(np.clip((res[py - 1, px] - res[py + 1, px]) / (2 * den), -0.5, 0.5))
    return np.array([(sx0 + px + dx_sub) - x0, (sy0 + py + dy_sub) - y0], dtype=np.float32), float(mx)


METHODS = ('V6', 'DIS', 'Farneback', 'NCC')
PARTS = {'approach':slice(3,10), 'outer':slice(10,14), 'wall':slice(14,17)}


def register(a, t, q, center, get, fields):
    result = {'V6':warp(q, get, t)}
    for name, field in fields.items():
        y, err = eval_dense_flow(q, *field)
        result[name] = y, err < 2.5
    shift, corr = local_ncc_shift(a[52],a[t],center)
    result['NCC'] = q+shift, np.full(len(q), corr >= .45)
    return result


def path_scores(images, z, curve, origin):
    """Per-frame contrast against both flanks at equal distances from the wall."""
    y = z[:,1]
    centered = y-origin
    dx = z[:,0]-np.polyval(curve,centered)
    result = []
    for w in (3,4,5):
        v = centered[:,None]+np.array([-w,0,w])
        xy = np.stack((dx[:,None]+np.polyval(curve,v), v+origin),-1)
        for image in images:
            val = bilinear(image,xy)
            result.append(val[:,[0,2]].min(1)-val[:,1])
    return np.asarray(result)


def summarize(data):
    times = np.array(sorted(data))
    values = np.array([data[t] for t in times])
    if not len(times):
        return dict(votes=None, frames=[])
    def window(win):
        x = values[np.isin(times,win),4]
        return dict(n=len(x), positive=int((x>0).sum()),
                    median=round(float(np.median(x)),3) if len(x) else None)
    near, early = window(NEAR), window(OTHER)
    enough = min(near['n'], early['n']) >= 3
    return dict(votes=sum(dual(x,times) for x in values.T) if enough else None,
                near=near, earlier=early, frames=times.tolist())


def assess(a, get, p, fine, records):
    fits = {r['t']:r['curve'] for r in records if r['sigma']==.7 and r['width']==4}
    core = corridor(p)
    anchor = core[0]
    heights = anchor[1]+np.arange(-4,4.01,.5)
    ends = np.column_stack((np.polyval(fits[52],heights-anchor[1]),heights))
    paths = np.array([np.linspace(anchor,b,17) for b in ends],dtype='f')
    joint = np.vstack((p[134][-8:],fine[:8])).astype('f')
    n = normal(joint)
    samples = [{k:{m:{} for m in METHODS} for k in PARTS} for _ in ends]
    seam = {m:{} for m in METHODS}
    for t in NEAR+OTHER:
        images = [gaussian_filter(a[t].astype('f'),sig) for sig in (.4,.7,1.1)]
        fields = dict(DIS=dis_pair(a[52],a[t]), Farneback=farneback_pair(a[52],a[t]))
        for name,(z,ok) in register(a,t,joint,p[54][0],get,fields).items():
            if ok[7:9].all():
                v = sample(images[1], z, n, 4)[7:9]
                seam[name][t] = bool(np.all(v>0))
        if t not in fits:
            continue
        origin = warp(core,get,t)[0][0,1]
        warped = register(a,t,paths.reshape(-1,2),anchor,get,fields)
        for method,(z,ok) in warped.items():
            scores = path_scores(images,z,fits[t],origin).reshape(9,len(paths),17)
            for i,good in enumerate(ok.reshape(-1,17)):
                for key,sl in PARTS.items():
                    if good[sl].all():
                        samples[i][key][method][t] = np.median(scores[:,i,sl],axis=1)
    result = []
    for end, item in zip(ends,samples):
        parts = {}
        for key,data in item.items():
            common = sorted(set.intersection(*(set(d) for d in data.values())))
            parts[key] = {m:summarize({t:d[t] for t in common}) for m,d in data.items()}
        result.append(dict(xy=end.round(2).tolist(), parts=parts))
    pair_frames = set.intersection(*(set(d) for d in seam.values()))
    pairs = {}
    for name,win in [('near',NEAR),('earlier',OTHER)]:
        ts = sorted(pair_frames.intersection(win))
        pairs[name] = dict(frames=ts,both_positive={m:sum(d[t] for t in ts) for m,d in seam.items()})
    return dict(B54=pairs,B70=result)


def main():
    from prepare import dataset, compute
    from v51.dsa_v5_guard import load
    from forest import audit
    from inlet import infer
    a = dataset()[0]
    old = load(ROOT/'outputs_v7'/'observed',7)
    folder = ROOT/'outputs_v8'/'observed'
    now = load(folder,8)
    fine = np.array(json.loads((folder/'subpixel_v8.json').read_text())['54'])
    quality = audit(old,now,fine)
    with redirect_stdout(sys.stderr):
        get = compute(a)
    tests, rows = infer(a,old[1],get)
    need(tests==json.loads((folder.parent/'B70.json').read_text())['main'],'B70 baseline changed')
    results = assess(a,get,now[1],fine,rows)
    results['audit'] = quality
    print(json.dumps(results,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
