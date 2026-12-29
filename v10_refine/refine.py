"""Subpixel proposal for a descending arm. Treat localization and attachment separately."""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d


def check(ok, message):
    if not ok:
        raise ValueError(message)


def propose(image, path, cap=.45, segment="end"):
    """Fit only the reference frame. Each scan line has one vote, even at a stair."""
    check(0 < cap < .5, 'Shift must preserve rasterization')
    path = np.asarray(path)
    check(np.array_equal(path, np.rint(path)) and len(path) >= 10, 'Expected a digital path')
    last = int(path[-1, 1])
    ys = np.arange(last-7, last+1)
    groups = [np.flatnonzero(path[:,1] == y) for y in ys]
    check(all(len(i) for i in groups) and np.all(np.diff(path[groups[0][0]:,1]) >= 0),
          'Expected a descending arm')
    old_x = np.array([path[i,0].mean() for i in groups])
    check(ys.min() >= 0 and ys.max() < len(image) and
          np.all((old_x >= 5) & (old_x < image.shape[1]-5)), 'Patch out of bounds')
    im = gaussian_filter(image.astype('f'), .7)
    fit = old_x.copy()
    valid = np.zeros(len(ys),bool)
    for i,(x,y) in enumerate(zip(old_x,ys)):
        if i == len(ys)-1:
            break
        mid = round(x)
        j = mid-3+int(im[y,mid-3:mid+4].argmin())
        l,c,r = im[y,j-1:j+2]
        if abs(j-mid)<3 and min(l,r)>=c and max(l,r)>c:
            fit[i] = j+np.clip((l-r)/(2*(l+r-2*c)), -.5, .5)
            valid[i] = True
    target = gaussian_filter1d(fit,1.,mode='nearest')
    new = path.astype(float)
    changes = []
    check(segment in ("end","upper"), "Unknown segment")
    interval = range(4,7) if segment=="end" else range(4)
    for i in interval:
        shift = float(np.clip(target[i]-old_x[i],-cap,cap)) if valid[i] else 0.
        new[groups[i],0] += shift
        changes.append([int(ys[i]),float(old_x[i]),round(float(target[i]),4),shift])
    check(np.array_equal(np.rint(new),path) and np.array_equal(new[[0,-1]],path[[0,-1]]),
          'Moved a digital point or endpoint')
    return new,changes


def combine(values, groups):
    return np.stack([values[...,idx].mean(-1) for idx in groups],axis=-1).mean(-1)


def summarize(rows):
    if len(rows)<3:
        return dict(n=len(rows), eligible=False)
    v = np.array(rows)
    # Each row is [variant, scale * width, metric]. Nominal sigma .7 and half-width 4.
    gain = v[:,1]-v[:,0]
    wins = (gain[:,:,1]>0).sum(0)
    improved = (np.median(gain[:,:,1],axis=0)>0) & (wins*2>len(rows))
    nominal = gain[:,4]
    return dict(n=len(rows),eligible=True,
                darker=round(float(np.median(-nominal[:,0])),3),
                gain=round(float(np.median(nominal[:,1])),3),
                improved=int(wins[4]), settings=int(improved.sum()),
                contrast=np.median(v[:,:,4,1],axis=0).round(3).tolist(),
                positive=(v[:,:,4,1]>0).sum(0).tolist(),
                mirror_gain=round(float(np.median(v[:,1,4,1]-v[:,2,4,1])),3))


def accepted(windows):
    """Require reproducible relative gain. Never grant an upstream connection."""
    return len(windows)==2 and all(len(w)==4 and all(
        s['eligible'] and s['darker']>0 and s['gain']>0 and s['settings']>=5
        and s['mirror_gain']>0 for s in w.values()) for w in windows)


def interval_evidence(part):
    """Per-window evidence of the original arm, separate from relative improvement."""
    result = {}
    for name,w in part['windows'].items():
        methods = w['metrics']
        reliable = len(methods)==4 and all(v['eligible'] for v in methods.values())
        if not reliable:
            result[name] = {'baseline_support':None, 'prefer_trial':False}
            continue
        supported = sum(v['contrast'][0] > 0 and 3*v['positive'][0] >= 2*v['n']
                        for v in methods.values())
        prefer = all(v['darker']>0 and v['gain']>0 and v['mirror_gain']>0
                     and v['settings']>=5 for v in methods.values())
        result[name] = dict(baseline_support=supported, prefer_trial=prefer)
    return dict(y_rows=[v[0] for v in part['changes']], windows=result,
                promote=part['apply_subpixel'])
