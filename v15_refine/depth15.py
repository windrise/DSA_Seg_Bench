"""Visibility of a candidate B54 band at fixed depths across B27.

All measurements are within-frame log display-intensity ratios. A positive
value means darker than the geometric mean of two same-radius flanks.
Injection tests readout after registration, not flow or scanner physics.
Nothing here infers or edits topology.
"""
import numpy as np
from scipy.ndimage import map_coordinates
from relative import coarse, sections, unit


def _read(im, xy):
    if not np.all(np.isfinite(xy) & (xy >= 0) & (xy <= np.array(im.shape[::-1])-1)):
        raise ValueError("probe outside image")
    return map_coordinates(im, [xy[..., 1], xy[..., 0]], order=1, output=float)


def _contrast(im, xy):
    a, b, c = np.moveaxis(np.log(np.maximum(1., _read(im, xy))), -1, 0)
    return .5*(a+c)-b


def _probe(q, s, root, slope=0., delta=0., radii=(-1, 0, 1), gap=5.):
    """Intersect each fixed-radius curve with a line. No extrapolation."""
    coords = []
    for radius in radii:
        z = q[:, 9+radius, :]
        d = (z-root) @ np.array([-slope, 1.])-delta
        hits = np.flatnonzero((d[1:] >= 0) & (d[:-1] < 0))
        if len(hits) != 1:
            raise ValueError("nonunique crossing")
        i = hits[0]
        cen = s[i]-d[i]*(s[i+1]-s[i])/(d[i+1]-d[i])
        if not gap <= cen <= s[-1]-gap:
            raise ValueError("missing flank")
        coords.append(np.array([np.interp(cen+np.array([-gap, 0., gap]), s, v)
                                for v in z.T]).T)
    return np.stack(coords)


def _measure(im, p, z, q, s, arm):
    # Recenter using only the B54 arm. Never optimize the B27 test signal.
    dy = np.arange(-2., 2.01, .25)
    score = _read(im, arm[None, :, 4, :]+dy[:, None, None]*[0, 1]+z).mean(axis=1)
    off = float(dy[score.argmin()])
    if abs(off) >= 2:
        raise ValueError("arm search boundary")
    shift = np.array([0., off])
    amp = float(np.median(_contrast(im, arm[:, [0, 4, 8]]+shift+z)))
    if amp <= 0:
        raise ValueError("no arm contrast")
    root = p[54][0]+shift
    profile = _contrast(im, _probe(q, s, root, radii=range(-9, 4))+z)
    bands = [float(b.mean()) for b in np.split(profile, [3, 6, 8, 11])]
    controls = [float(_contrast(im, _probe(q, s, root, delta=d)+z).mean())
                for d in (-6, 6)]
    gaps = [float(_contrast(im, _probe(q, s, root, gap=g)+z).mean()) for g in (4, 6)]
    # Fixed synthetic stripe per direction. Move the probes, not the stripe.
    y, x = np.ogrid[:im.shape[0], :im.shape[1]]
    cx, cy = root+z
    observed, gains = [], []
    for m in (0., .125, .25):
        probes = np.stack([_probe(q, s, root, m, d) for d in (0, -1, 1)])+z
        dist = ((y-cy)-m*(x-cx))/np.hypot(1, m)
        synth = np.rint(im*np.exp(-amp*np.exp(-.5*(dist/1.5)**2)))
        v = _contrast(im, probes).mean(axis=1)
        observed.append(v.tolist())
        gains.append((_contrast(synth, probes).mean(axis=1)-v).tolist())
        if m == 0:
            far = np.stack([_probe(q, s, root, delta=d) for d in (-2, 2)])+z
            gain2 = (_contrast(synth, far)-_contrast(im, far)).mean(axis=1).tolist()
    return dict(sweep=sweep(im, q, s, root, z, amp), offset=off, arm=amp, profile=profile.tolist(), bands=bands, controls=controls,
                gap46=gaps, center=observed, gain=gains, gain2=gain2)


def depth_check(a, p):
    """Exploratory fixed windows. Medians are across frames, not independent trials."""
    windows = dict(early=list(range(18, 27)), late=[36, 37, 38, 39, 41, 48, 50, 51, 53])
    q, _ = sections(p[27], 0, len(p[27]), 9)
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q[:, 9], axis=0), axis=1))]
    arm, _ = sections(p[54], 2, 12, 4)
    wall, _ = sections(p[27], 25, 50, 10, True)
    ref = unit(a[52], wall)
    out = dict(bands_r=[[-9,-7],[-6,-4],[-3,-2],[-1,1],[2,3]], slopes=[0,.125,.25],
               delta_y=[0,-1,1], control_y=[-6,6], gain2_y=[-2,2], frames={})
    for name, times in windows.items():
        keep = []
        for t in times:
            z, c = coarse(a[52], a[t], p[54][0], 28, 58)
            w, r = coarse(a[52], a[t], p[54][0], 38, 58)
            delta = float(np.linalg.norm(z-w))
            ncc = float((ref*unit(a[t], wall+z)).sum(-1).mean())
            row = dict(shift=z.tolist(), ncc=[c, r], delta=delta, wall_ncc=ncc)
            out['frames'][str(t)] = row
            if max(abs(np.r_[z,w])) >= 58 or min(c, r) < .4 or delta > 2 or ncc < .85:
                row['reject'] = 'registration'
                continue
            try:
                row.update(_measure(a[t], p, z, q, s, arm))
            except ValueError as exc:
                row['reject'] = str(exc)
                continue
            keep.append(t)
        keys = ('arm','bands','controls','gap46','center','gain','gain2')
        med = {k:np.median([out['frames'][str(t)][k] for t in keep],axis=0).tolist()
               for k in keys} if keep else {}
        out[name] = dict(accepted=keep, median=med, sweep=summarize_sweep(out['frames'], keep))
    return out


def sweep(im, q, s, root, z, amp):
    """Search a five-pixel range, also at two displaced reference positions.

    Simulated horizontal bands are shifted before sampling. Maximize over
    exactly the same five offsets on native, displaced and augmented scans.
    """
    grid = np.arange(-2, 3)
    xy = np.stack([_probe(q, s, root, delta=d) for d in range(-8, 9)])+z
    scores = _contrast(im, xy).mean(-1)
    native = scores[6:11]
    blanks = [scores[:5].max(), scores[-5:].max()]
    corridor = []
    for d in grid:
        zz = _probe(q, s, root, delta=d, radii=range(-9, 4))+z
        profile = _contrast(im, zz)
        corridor.append([float(part.mean()) for part in np.split(profile, [3, 6, 8, 11])])
    y = np.arange(len(im))[:, None]-(root+z)[1]
    augmented = []
    for strength in (.25, .5, 1.):
        gains = []
        for offset in (-2, 0, 2):
            stripe = np.exp(-.5*((y-offset)/1.5)**2)
            synth = np.rint(im*np.exp(-amp*strength*stripe))
            gains.append(float(_contrast(synth, xy[6:11]).mean(-1).max()-native.max()))
        augmented.append(gains)
    return dict(corridor=corridor, across=scores.tolist(), response=native.tolist(), peak=int(grid[native.argmax()]),
                maximum=float(native.max()), controls=np.array(blanks).tolist(),
                gains=augmented)


def summarize_sweep(frames, keep):
    scans = [frames[str(t)]['sweep'] for t in keep]
    if len(scans) < 2:
        return None
    summary = {k:np.median([r[k] for r in scans], axis=0).tolist()
               for k in ("maximum", "controls", "gains", "response", "across", "corridor")}
    for k in ('maximum', 'bands'):
        values = [r['maximum'] for r in scans] if k == 'maximum' else [
            frames[str(t)]['bands'][3] for t in keep]
        loo = [np.median(np.delete(values, i)) for i in range(len(values))]
        summary['omit_'+k] = [float(min(loo)), float(max(loo))]
    return summary
