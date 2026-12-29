"""Local motion and projection controls for two separately tracked arms."""
import numpy as np
from scipy.ndimage import map_coordinates


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sample(image, xy):
    h, w = image.shape
    require(np.isfinite(xy).all() and (xy >= 0).all() and
            (xy <= [w-1, h-1]).all(), 'Out-of-field sample')
    return map_coordinates(image, [xy[..., 1], xy[..., 0]], order=1, output=float)


def arm_rows(arm, distances):
    rows = [arm[arm[:, 1] == arm[-1, 1]-i] for i in distances]
    require(all(len(r) for r in rows), 'Expected a descending arm')
    return np.array([r.mean(axis=0) for r in rows])


def anchors(up, out):
    """Mask the junction. Fit at 6–10 rows/columns, validate at 3–5."""
    d = np.r_[6:11, 3:6]
    require(np.array_equal(out[:11, 0]-out[0, 0], np.arange(11)), 'Unexpected outgoing arm')
    return np.stack([arm_rows(up, d), out[d]])


def profiles(image, points, offsets):
    """Horizontal scans of B134, vertical scans of B54. No along-arm fitting."""
    distance = np.arange(-4, 4.01, .5)[None, :] + offsets[:, None]
    z = points[:, None, :, None, :] + (
        distance[None, :, None, :, None] * np.eye(2)[:, None, None, None, :])
    p = sample(image, z)
    p -= p.mean(-1, keepdims=True)
    # Nearly flat profiles contain no usable motion information.
    return p / np.maximum(1., np.linalg.norm(p, axis=-1, keepdims=True))


def registration(reference, image, z, valid):
    """Per-arm residual from distant rows only. Held rows never set its value."""
    offsets = np.arange(-3., 3.01, .125)
    scores = (profiles(image, z, offsets) * reference).sum(-1)
    fit = np.median(scores[:, ::2, :5], axis=2)
    test = np.median(scores[:, :, 5:], axis=2)
    record = []
    for k in range(2):
        peak = int(fit[k].argmax())
        check = int(test[k, ::2].argmax())
        # Half step towards the measured offset to limit extrapolation.
        shift = float(offsets[2*peak] / 2)
        target = float(offsets[2*check])
        before = float(test[k, 24])
        after = float(test[k, peak+12])
        reasons = []
        if not valid[k].all():
            reasons.append('flow')
        if min(fit[k, peak], test[k, 2*check]) < .65:
            reasons.append('weak')
        if abs(shift) > 1 or abs(target) >= 3:
            reasons.append('range')
        if abs(target-2*shift) > 1:
            reasons.append('inconsistent')
        record.append(dict(valid=bool(valid[k].all()), shift=shift, target=target,
                           fit=float(fit[k, peak]), check=float(test[k, 2*check]),
                           ncc=[before, after], residual=[abs(target), abs(target-shift)],
                           reject=reasons))
    return record


def probes(up, out, normals, separate):
    """Freeze a short competing projection, its continuation and an internal control."""
    slope = np.polyfit(*out[:8].T, 1)[0]
    tangent = np.array([1., slope]) / np.hypot(1, slope)
    cross = np.array([-tangent[1], tangent[0]])
    def back(start):
        return out[0] - np.arange(start, start+5)[:, None]*tangent
    return {'tip': (up[-1:], normals[0], 0), 'start': (out[:1], normals[1], 1),
            'end134': (up[-1:], separate[0], 0), 'end54': (out[:1], separate[1], 1),
            'up': (arm_rows(up, range(1, 6)), np.array([1., 0.]), 0),
            'left': (back(2), cross, 1), 'far': (back(7), cross, 1),
            'forward': (out[2:7], cross, 1)}


def score(image, points, n, width):
    """Both original side contrasts plus a symmetric fourth difference.

    The central response must beat two fixed offsets. Never replace a missing
    flank by the brighter one or choose the best location in the new frame.
    """
    d = np.array([0, -2, 2])[:, None] + np.array([-1., -.5, 0, .5, 1.])*width
    xy = points[:, None, None, :] + d[None, :, :, None]*n
    y = sample(image, xy).mean(0)
    diff = y-y[:, 2:3]
    sides = diff[0, [0, 4]]
    k = (4*(diff[:, 1]+diff[:, 3])-(diff[:, 0]+diff[:, 4]))/6
    ridge = bool(k[0] > max(1.e-6, k[1], k[2]))
    bilateral = bool(sides.min() > 1.e-6)
    return dict(sides=sides.tolist(), k=k.tolist(), bilateral=bilateral,
                mean=bool(sides.mean() > 1.e-6), ridge=ridge, strict=ridge and bilateral)


def measure(image, sites, motion, width, corrected):
    result = {}
    for name, (z, n, side) in sites.items():
        q = z + np.eye(2)[side]*motion[side]['shift'] if corrected else z
        result[name] = score(image, q, n, width)
    for label, a, b in (('pair','tip','start'), ('split','end134','end54')):
        result[label] = {k:result[a][k] and result[b][k]
                         for k in ('bilateral', 'mean', 'ridge', 'strict')}
    return result
