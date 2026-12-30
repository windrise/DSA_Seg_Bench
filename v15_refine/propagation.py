"""Local wash-in timing on the original grey scale. No graph edits or gap filling."""
from itertools import product

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from relative import coarse, sections

FRAMES = tuple(range(17, 26))
RADII = (28, 36, 42)
LEVELS = (.2, .3, .4, .5)
SITES = ('up', 'wall', 'gap', 'near', 'far', 'down')
PAIRS = (('wall', 'near'), ('near', 'far'), ('up', 'down'), ('gap', 'near'))


def track(a, origin, radius, chain):
    """Direct registrations from t18 or backward propagation from t21.

    The weak t17 always uses a short t18 -> t17 step. Never use the
    unconstrained global optimum for t17 or extrapolate through t26-28.
    """
    rows = {}
    for t in reversed(FRAMES):
        prev = t+1 if t < (21 if chain else 18) else 52
        start = np.zeros(2) if prev == 52 else np.array(rows[prev]['shift'])
        limit = 60 if prev == 52 else 20
        shift, score = coarse(a[prev], a[t], origin+start, radius, limit)
        ok = (np.max(np.abs(shift)) < limit-.5 and np.isfinite(score) and
              score >= (.3 if prev == 52 else .5) and
              (prev == 52 or rows[prev]['valid']))
        rows[t] = dict(shift=(start+shift).tolist(), ref=prev,
                       ncc=float(score), valid=bool(ok))
    return rows


def sample(im, q):
    if not (np.isfinite(q).all() and (q >= 0).all() and
            (q <= np.array(im.shape[::-1])-1).all()):
        raise ValueError('Off-image sample')
    return map_coordinates(im, [q[..., 1], q[..., 0]], order=1, output=float)


def density(im, q, mode='log'):
    """q has three positions per site: flank, centre, flank."""
    left, centre, right = np.moveaxis(sample(im, q), -1, 0)
    flank = (left+right)/2
    if mode == 'weak':
        flank = np.minimum(left, right)
    if mode == 'linear':
        return flank-centre
    return 100*np.log((1+flank)/(1+centre))


def probe(p, slope, width=4):
    points = {}
    for key, lo, hi in [('up', 9, 24), ('wall', 26, 39), ('down', 44, 52)]:
        q, _ = sections(p[27], lo, hi, 9)
        points[key] = q[:, [0, 9, 18]]
    # Horizontal extension is a hypothesis only, not a centreline.
    step = np.arange(-6, 0)
    gap = p[54][0]+np.column_stack([step, step*0.])
    points['gap'] = gap[:, None, :]+np.array([[0, -width], [0, 0], [0, width]])
    for key, lo, hi in [('near', 3, 13), ('far', 28, 40)]:
        q = p[54][lo:hi].copy()
        q[:, 1] += (np.arange(lo, hi)-6)*slope
        points[key] = q[:, None, :]+np.array([[0, -width], [0, 0], [0, width]])
    return points


def calibrate(images, p, rows):
    """Fit one shear across all frames using only the late plateau."""
    steps = np.arange(-18, 7)/100
    late = [t for t in FRAMES[-4:] if rows[t]['valid']]
    if len(late) < 3:
        return None
    q = np.stack([probe(p, s)['far'] for s in steps])
    scores = np.mean([np.median(density(images[t], q+rows[t]['shift']), axis=-1)
                      for t in late], axis=0)
    best = int(scores.argmax())
    if best in (0, len(steps)-1):
        return None
    return float(steps[best])


def crossing(trace, level, floor=5.):
    """First *observed* two-frame crossing. No timing across missing frames."""
    if len(trace) != len(FRAMES) or any(x is None for x in trace):
        return None
    plateau = np.median(trace[-4:])
    if not np.isfinite(trace).all() or plateau < floor:
        return None
    above = np.asarray(trace) >= plateau*level
    return next((t for t, hit in zip(FRAMES, above[:-1] & above[1:]) if hit), None)


def readout(images, p, rows, slope, bias, width=4, mode='log'):
    points = probe(p, slope, width)
    return {k:[float(np.median(density(images[t], xy+rows[t]['shift']+[0, bias], mode)))
               if rows[t]['valid'] else None for t in FRAMES] for k, xy in points.items()}


def counts(trials):
    result = {}
    for left, right in PAIRS:
        tally = dict(later=0, same=0, earlier=0, missing=0)
        for tr in trials:
            x, y = tr['first'][left], tr['first'][right]
            tag = ('missing' if x is None or y is None else 'later' if y > x
                   else 'earlier' if y < x else 'same')
            tally[tag] += 1
        result[left+'_'+right] = tally
    return result


def background(images, rows, p, slope):
    """Fixed detector coordinates, only a drift check, not pre-bolus tracks."""
    if slope is None or not rows[17]['valid']:
        return {}
    z = rows[17]['shift']
    return {k:[float(np.median(density(images[t], xy+z))) for t in (14, 15, 16)]
            for k, xy in probe(p, slope).items()}


def study(a, p):
    images = {t:gaussian_filter(a[t].astype(float), .8) for t in range(14, 26)}
    paths, trials = {}, []
    for r, chain in product(RADII, (False, True)):
        rows = track(a, p[54][0], r, chain)
        slope = calibrate(images, p, rows)
        name = ('chain' if chain else 'direct')+str(r)
        base = background(images, rows, p, slope)
        paths[name] = dict(rows=rows, slope=slope, background=base)
        for group, bias, width, mode in [('base', 0, 4, 'log'), ('offset', -1, 4, 'log'),
                                         ('offset', 1, 4, 'log'), ('linear', 0, 4, 'linear'),
                                         ('narrow', 0, 3, 'log'), ('wide', 0, 5, 'log'),
                                         ('weak', 0, 4, 'weak'), ('rigid', 0, 4, 'log'),
                                         ('background', 0, 4, 'log')]:
            adjusted = 0. if group == 'rigid' else slope
            signals = (readout(images, p, rows, adjusted, bias, width, mode)
                       if adjusted is not None else {k:[None]*len(FRAMES) for k in SITES})
            if group == 'background' and base:
                signals = {k:[float(y-np.median(base[k])) if y is not None else None
                              for y in x] for k, x in signals.items()}
            if group == 'base':
                paths[name]['curves'] = signals
            for level in LEVELS:
                first = {k:crossing(x, level) for k, x in signals.items()}
                trials.append(dict(group=group, path=name, bias=bias, level=level, first=first))
    groups = sorted({tr['group'] for tr in trials})
    summary = {g:counts([tr for tr in trials if tr['group'] == g]) for g in groups}
    return dict(frames=FRAMES, paths=paths, trials=trials, counts=summary)
