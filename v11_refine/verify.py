"""Frame-matched diagnostics. This module cannot modify the observed forest."""
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), *(str(ROOT/k) for k in ('v8_refine','v7_local','v6_time'))]
from crosscheck import warp
from profile7 import normal
from evidence import NEAR, OTHER
from probes import require, anchors, probes, profiles, registration, measure

WINDOWS = dict(near=NEAR, earlier=OTHER)
SETTINGS = [(sigma, width) for sigma in (.4, .7, 1.1) for width in (3, 4, 5)]


def clearance(q, sites, motion, offsets):
    """Distance of a set of samples to the nearest tracked B27 sample.

    Low-confidence B27 positions remain unknown. A clearance is a projection
    diagnostic, never a radius estimate or proof of isolation.
    """
    pts, ok = q
    tree = cKDTree(pts)
    info = {}
    for k, (z, n, side) in sites.items():
        x = z + np.eye(2)[side]*motion[side]['shift']
        d, j = tree.query(x[:, None, :] + np.asarray(offsets)[:, None]*n)
        info[k] = float(d.min()) if ok[j].all() else None
    return info


def frame(t, raw, get, fixed, template, tracks, adjacent):
    def move(x):
        return (x, np.ones(len(x), bool)) if t == 52 else warp(x, get, t)
    z, valid = move(fixed.reshape(-1, 2))
    imgs = {s: gaussian_filter(raw.astype('f'), s) for s in (.4, .7, 1.1)}
    arms = registration(template, imgs[.7], z.reshape(fixed.shape),
                        valid.reshape(fixed.shape[:2]))
    sites, invalid = {}, []
    for k, (x, n, i) in tracks.items():
        y, ok = move(x)
        if not ok.all():
            invalid.append(k)
        sites[k] = y, n, i
    adj = move(adjacent)
    dist = clearance(adj, sites, arms, [-4, 4])
    envelope = clearance(adj, sites, arms, np.arange(-6, 7, 2))
    trials = {mode: [measure(imgs[s], sites, arms, w, mode == 'local')
                     for s, w in SETTINGS] for mode in ('base', 'local')}
    reject = [name+'_'+why for name, arm in zip(('134', '54'), arms)
              for why in arm['reject']]
    if invalid:
        reject.append('probe_flow')
    return dict(arms=arms, rejected=reject, invalid=invalid, b27=dist, envelope=envelope, trials=trials,
                xy={k:z.tolist() for k,(z,n,i) in sites.items()})


def strong(positive, total):
    return total >= 3 and positive*3 >= total*2


def summary(rows, frames):
    def count(ids, mode, index, region, rule):
        return sum(rows[t]['trials'][mode][index][region][rule] for t in ids)

    # Compare registration on ALL paired flow-valid frames, before local
    # correlation, agreement or projection screening. Keep failures visible.
    paired = [t for t in frames if all(m['valid'] for m in rows[t]['arms'])]
    metrics = {}
    for i, name in enumerate(('134', '54')):
        metrics[name] = {k:np.mean([rows[t]['arms'][i][k] for t in paired], axis=0).tolist()
                         if paired else None for k in ('ncc', 'residual')}
    passed = [t for t in frames if not rows[t]['rejected']]
    clear = [t for t in passed if all(rows[t]['envelope'][k] is not None and
                                     rows[t]['envelope'][k] > 3
                                     for k in ('tip','start','end134','end54'))]
    legacy = [t for t in frames if not set(rows[t]['invalid']).intersection(('tip', 'start'))]

    def aggregate(ids):
        counts = {}
        for mode in ('base','local'):
            counts[mode] = {k:[count(ids, mode, j, k, 'strict') for j in range(len(SETTINGS))]
                            for k in ('pair','split','tip','start','end134','end54','up','forward','left','far')}
        return dict(frames=ids, strict=counts)
    return dict(all=frames, flow_valid=paired, motion=metrics,
                legacy={k:count(legacy, 'base', 4, 'pair', k) for k in ('bilateral','mean')},
                legacy_frames=legacy, screened=aggregate(passed), clear=aggregate(clear))


def verdict(windows):
    """No topology writes even if a case warrants reviewing the parent."""
    reasons = set()
    require(set(windows) == set(WINDOWS), 'Need both windows')
    for window in windows.values():
        for subset in ('screened','clear'):
            group = window[subset]
            total = len(group['frames'])
            if total < 3:
                reasons.add('small_sample')
                continue
            for mode in ('base', 'local'):
                counts = group['strict'][mode]
                for key in ('pair', 'split', 'forward'):
                    v = counts[key]
                    if not strong(v[4], total) or sum(strong(x,total) for x in v) < 5:
                        reasons.add('weak_control' if key=='forward' else 'weak_seam')
                if strong(counts['left'][4], total):
                    reasons.add('competing_projection')
    return dict(state='KEEP_OPEN' if reasons else 'REVIEW_ONLY',
                reasons=sorted(reasons), attach=False)


def assess(a, get, p, prior):
    up, out = p[134], p[54]
    fixed = anchors(up, out)
    template = profiles(gaussian_filter(a[52].astype('f'), .7), fixed, np.zeros(1))
    separate = np.vstack([normal(up)[-1], normal(out)[0]])
    sites = probes(up, out, normal(np.vstack([up[-8:], out[:8]]))[7:9], separate)
    rows = {t:frame(t, a[t], get, fixed, template, sites, p[27]) for t in [52]+NEAR+OTHER}
    windows, full = {}, {}
    for k, ts in WINDOWS.items():
        matched = prior[k]['seam_frames']
        require(matched == sorted(set(matched)) and set(matched) <= set(ts), 'Invalid V10 set')
        windows[k] = summary(rows, matched)
        require(windows[k]['legacy_frames'] == matched and
                windows[k]['legacy']['bilateral'] == prior[k]['both_positive']['V6'],
                'V10 paired baseline not reproduced')
        full[k] = summary(rows, ts)
    return dict(windows=windows, expanded=full, decision=verdict(windows),
                sensitivity=verdict(full), settings=SETTINGS, rows=rows,
                normals={k:n.tolist() for k,(_,n,i) in sites.items()})
