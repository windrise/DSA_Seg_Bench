"""Estimate the outgoing B54 center separately from parent identification."""
import numpy as np
from scipy.ndimage import gaussian_filter
from profile7 import normal, sample, contrast, strong, need
from track import tracks, pivot
from evidence import NEAR, OTHER


def refine54(reference, branch):
    """Move only the outgoing arm. Drop the shared parent pixel from its representation."""
    q = np.asarray(branch, dtype=float).copy()
    im = gaussian_filter(reference.astype('f'), .7)
    x, y = q[1:9].astype(int).T
    need(len(x) == 8 and np.all(np.diff(x) == 1), "Unexpected outgoing geometry")
    need(np.all((y > 0) & (y + 1 < len(im))), "Out of bounds")
    l, c, r = im[y-1, x], im[y, x], im[y+1, x]
    denom = l+r-2*c
    shift = np.where(denom > 0, (l-r)/np.maximum(.01, 2*denom), 0.)
    q[1:9, 1] += np.clip(shift, -.45, .45)
    need(np.array_equal(np.rint(q), branch), "Digital line changed")
    return q[1:]


def evaluate(a, p, get):
    fine = refine54(a[52], p[54])
    joint = np.vstack((p[134][-8:], p[54][1:9]))
    moved = joint.astype(float)
    moved[8:] = fine[:8]
    n = normal(joint)  # same normals for paired comparisons
    def warp(q, t):
        z, e, e2, d = tracks(q.astype('f'), get, t, pivot(t))
        return z, (e < 2.5) & (e2 < 3) & (d < 3)
    pairs = {}
    for t in NEAR+OTHER:
        y, ok = warp(joint, t)
        z, oz = warp(moved, t)
        valid = (ok & oz)[8:]
        if valid.sum() >= 4:
            pairs[t] = y, z, valid
    sweep = []
    for sigma in (.4, .7, 1.1):
        ims = {t:gaussian_filter(a[t].astype('f'), sigma) for t in [52]+NEAR+OTHER}
        for w in (3, 4, 5):
            record = {}
            for t,(y,z,valid) in pairs.items():
                record[t] = [float(np.median(sample(ims[t], v, n, w)[8:][valid])) for v in (y,z)]
            def summary(win):
                values = [record[t] for t in win if t in record]
                need(len(values) >= 3, 'Insufficient frames')
                return np.median(values, axis=0).round(2).tolist()
            seam = [bool(strong(contrast(ims,get,q,w,slice(6,10)))) for q in (joint,moved)]
            sweep.append(dict(sigma=sigma, width=w, near=summary(NEAR), other=summary(OTHER),
                              hit=sum(b>a for a,b in record.values()), total=len(record),
                              seam=seam, pairs=record))
    support = np.sum([r['seam'] for r in sweep], axis=0).tolist()
    return fine, dict(paired=sweep[4], seam=support, sweep=sweep)
