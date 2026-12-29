"""Read-only V8 audit: isolate motion, sampling geometry and scoring length.

Run from the project root with the private sequence and V7/V8 baselines.
No edges are written. The two B70 paths are probes, not centerline decisions.
"""
from pathlib import Path
from contextlib import redirect_stdout
import sys
import json
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "v6_time"), str(ROOT / "v7_local")]
from profile7 import normal, sample, contrast, strong, need
from track import interp, tracks, pivot
from evidence import NEAR, OTHER
from inlet import corridor


def warp(q, get, t):
    z, e, e2, d = tracks(q.astype('f'), get, t, pivot(t))
    return z, (e < 2.5) & (e2 < 3) & (d < 3)


def seam_sweep(a, p, fine, get):
    """Hold registration fixed. Vary the tangent context separately from the scored span."""
    joint = np.vstack([p[134][-8:], fine[:8]])
    counts = {}
    for sigma in (.4, .7, 1.1):
        images = {t: gaussian_filter(a[t].astype('f'), sigma) for t in [52]+NEAR+OTHER}
        for h in (3, 8):
            arm = joint[8-h:8+h]
            result = counts.setdefault(2*h, dict(support={2:0, 4:0, 6:0}))
            for w in (3, 4, 5):
                for k in (1, 2, 3):
                    scores = contrast(images, get, arm, w, slice(h-k,h+k))
                    result['support'][2*k] += int(strong(scores))
            if sigma != .7:
                continue
            # Require both pixels, no compensation by the stronger neighboring arm.
            for name, window in [('near', NEAR), ('earlier', OTHER)]:
                pairs = {}
                for t in window:
                    z, ok = warp(arm, get, t)
                    if ok[h-1:h+1].all():
                        vals = sample(images[t],z,normal(arm),4)[h-1:h+1]
                        pairs[t] = vals.round(3).tolist()
                need(len(pairs) >= 3, "Not enough valid pairs")
                result[name] = dict(both_positive=sum(min(v)>0 for v in pairs.values()),
                                    n=len(pairs), paired_contrast=pairs)
    return counts


def wall_controls(a, p, get, records):
    """Same tracked centers, three different choices of flanking samples."""
    core = corridor(p)
    baseline = np.vstack([core[0], core[3:5]])
    uphill = np.vstack([core[0], core[3:8]])
    uphill[1:,1] = core[0,1] - np.array([0,0,0,1,1])
    methods = {}
    for r in records:
        t = r['t']
        if t == 52 or r['width'] != 4 or r['sigma'] != .7:
            continue
        img = gaussian_filter(a[t].astype('f'), .7)
        y0 = warp(core,get,t)[0][0,1]
        def wall(y):
            return np.polyval(r['curve'], y-y0)
        for path, q in [('outward', baseline), ('uphill', uphill)]:
            z, ok = warp(q, get, t)
            if not ok.all():
                continue
            tangent = q[-1]-q[0]
            for mode in ('vertical','chord_normal','equal_wall_distance'):
                v = tangent[::-1]*[-1,1] if mode == 'chord_normal' else np.array([0.,1.])
                delta = 4*v/np.linalg.norm(v)
                flanks = z[1:,None,:] + np.array([-delta,delta])
                if mode == 'equal_wall_distance':
                    flanks[:,:,0] += wall(flanks[:,:,1])-wall(z[1:,1,None])
                d = flanks[:,:,0]-wall(flanks[:,:,1])
                values = interp(img,flanks).min(1)-interp(img,z[1:])
                methods.setdefault((path,mode),{})[t] = (values,d.max(1))
    # Use the same frame set even if only one hypothesis was rejected.
    need(len(methods)==6, "Missing control")
    common = set.intersection(*(set(data) for data in methods.values()))
    report = {}
    for (path,mode), data in methods.items():
        for n in ([2] if path=='outward' else [2,5]):
            summary = {}
            for name, window in [('near', NEAR), ('earlier', OTHER)]:
                subset = [data[t] for t in window if t in common]
                need(len(subset)>=3, "Not enough common frames")
                med = np.array([np.median(v[:n]) for v,d in subset])
                summary[name] = dict(positive=int((med>0).sum()),frames=len(med),
                    median=round(float(np.median(med)),2), centers=n*len(med),
                    within_wall_margin=sum(int((d[:n]>=-1).sum()) for v,d in subset))
            report.setdefault(path+str(n),{})[mode] = summary
    return dict(frames=sorted(common), comparisons=report)


def main():
    from prepare import dataset, compute
    from v51.dsa_v5_guard import load
    from inlet import infer
    from junction import refine54
    a = dataset()[0]
    with redirect_stdout(sys.stderr):
        get = compute(a)
    p = load(ROOT/'outputs_v7'/'observed',7)[1]
    v8 = ROOT/'outputs_v8'
    fine = np.asarray(json.loads((v8/'observed/subpixel_v8.json').read_text())['54'])
    need(np.array_equal(fine,refine54(a[52],p[54])), "Unexpected B54 baseline")
    tests, rows = infer(a,p,get)
    saved = json.loads((v8/'B70.json').read_text())
    need(tests == saved['main'], "Unexpected inlet baseline")
    result = dict(B54=seam_sweep(a,p,fine,get), B70=wall_controls(a,p,get,rows))
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
