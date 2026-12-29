"""Read-only validation of reference-selected curves on fixed V11 frames."""
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
from curves import (SETTINGS, bank, choose, margins, need, null_control, paired,
                    prefixes, sample)

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), *(str(ROOT/d) for d in
                           ('v11_refine','v8_refine','v7_local','v6_time'))]
from crosscheck import warp
from profile7 import normal
from probes import score


def move(q, t, get):
    if t==52:
        return q.copy(), np.ones(q.shape[:-1], bool)
    xy, ok = warp(q.reshape(-1,2), get, t)
    return xy.reshape(q.shape).astype(float), ok.reshape(q.shape[:-1])


def search(a, get, out, rows, near, earlier):
    q, n, acc, straight = bank(out)
    ref = margins(a[52], q, n)
    winners = choose(ref, acc)
    ids = near+earlier
    need(len(set(ids))==len(ids) and 52 not in ids, 'Reference leakage or duplicate frame')
    tests = []
    for t in ids:
        z, ok = move(q, t, get)
        good = prefixes(ok)
        need(not rows[t]['rejected'], 'Expected accepted V11 frame')
        dy = rows[t]['arms'][1]['shift']
        metrics = [margins(a[t], z+[0,d], n) for d in (0,dy)]
        tests.append(np.where(good, metrics, -np.inf))
    tests = np.asarray(tests)
    def evaluate(level):
        counts, passes = paired(tests,list(range(len(near))),list(range(len(near),len(ids))),level)
        good = passes & (ref>level)
        return counts,good
    counts,good = evaluate(0)
    _, strict = evaluate(2)
    # Aggregate search coverage is diagnostic only. Never re-rank using test frames.
    coverage = (good[4] & (good.sum(0)>=5)).sum(0)
    def summary(i,j):
        return dict(path=q[i,:2*j+3].tolist(), nominal=counts[:,:,4,i,j].tolist(),
                    settings=int(good[:,i,j].sum()), robust=int(strict[:,i,j].sum()),
                    reference=float(ref[4,i,j]), default=bool(good[4,i,j]),
                    valid=np.isfinite(tests[:,:,4,i,j]).all(1).tolist())
    selected = [summary(i,j) for j,i in enumerate(winners)]
    control = [summary(straight,j) for j in range(len(winners))]
    return dict(n=len(q), frames=[near,earlier], selected=selected, straight=control,
                coverage=coverage.tolist(), settings=SETTINGS, ids=winners.tolist(),
                null=null_control(q[[winners[2],straight]],n[[winners[2],straight]],out))


def projected_wall(a, get, p, rows, times, line):
    """Estimate opposite-wall half-width from the steepest outward rise.
    Project onto the near side for a sensitivity check, not a subtraction mask.
    """
    result = {}
    for t in [52]+times:
        z, good = move(line,t,get)
        z[:,1] += rows[t]['arms'][1]['shift']
        track, valid = move(p[27],t,get)
        u = gaussian_filter1d(track, 2., axis=0)
        n = normal(u)
        dist, j = cKDTree(u).query(z)
        # Orient using the near end of the probe in this frame.
        if np.dot(n[j[0]], z[0]-u[j[0]]) < 0:
            n *= -1
        off = np.arange(0,13.01,.25)
        im = gaussian_filter(a[t].astype('f'), .7)
        s = sample(im, u[:,None,:]-off[:,None]*n[:,None,:])
        grad = gaussian_filter1d(s, .9/.25, axis=1, order=1)/.25
        keep = (off>2)&(off<10)
        idx = grad[:,keep].argmax(1)
        width = off[keep][idx]
        quality = (idx>0)&(idx<keep.sum()-1)&(grad[:,keep].max(1)>0)
        reliable = good & valid[j] & quality[j]
        w = gaussian_filter1d(width,2.)[j]
        result[t] = dict(radius=w.tolist(), clearance=(dist-w).tolist(),
                         valid=reliable.tolist())
    return result


def correlation(x,y):
    if len(x)<3 or min(np.std(x),np.std(y))<1e-6:
        return None
    return float(np.corrcoef(x,y)[0,1])


def timing(a, rows, normals):
    """Matched zero-lag analysis with shifted controls. Do not fill frame gaps."""
    ids = sorted(t for t in rows if t!=52 and not rows[t]['rejected'])
    sites = [('left',0),('forward',0),('up',0),('left',-5),('left',5)]
    data = {}
    for t in ids:
        im = gaussian_filter(a[t].astype('f'),.7)
        row = rows[t]
        values = []
        for name,shift in sites:
            i = 0 if name=='up' else 1
            n = np.array(normals[name])
            points = np.array(row['xy'][name])+shift*n+np.eye(2)[i]*row['arms'][i]['shift']
            values.append([score(im,points,n,w) for w in (3,4,5)])
        data[t]=values
    result = dict(frames=ids, sites=sites, widths=[])
    for j,w in enumerate((3,4,5)):
        def curve(k,times,lag=0):
            return [data[t+lag][k][j]['k'][0] for t in times]
        c = curve(0,ids)
        shifts = {}
        for h in (1,2):
            centers = [t for t in ids if all(t+d in data for d in range(-h,h+1))]
            shifts[h] = dict(times=centers,r=[correlation(curve(0,centers),curve(1,centers,lag))
                                              for lag in range(-h,h+1)])
        result['widths'].append(dict(width=w, left=c, forward=curve(1,ids), up=curve(2,ids),
            same=[correlation(c,curve(k,ids)) for k in (1,2)], lags=shifts,
            passed=[sum(data[t][k][j]['strict'] for t in ids) for k in range(len(sites))]))
    return result
